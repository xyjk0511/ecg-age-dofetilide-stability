"""预测器接口与冻结预处理（PREREG2.md §3.4 + 第一阶段主预处理）。

预处理（冻结，scale=2、不去基线）：
  1. resample_poly 1000 Hz -> 400 Hz（scipy.signal.resample_poly，
     抗混叠滤波属固定步骤）；
  2. mV 乘 scale；
  3. 居中补零到 4096（4000 -> 前后各 48 点），float32；
  4. 不逐记录标准化、不校正、不去趋势、不额外滤波；
  5. use_all_leads=True 时按作者实现由 I、II 重建 III/AVR/AVL/AVF；
     本实现的输入 12 导联齐全，重建只对缺失肢体导联生效（合成输入
     恒有全 12 导联时结果与作者实现对齐全输入的输出一致）。

预测器接口可替换：
  - Predictor 协议：predict(x_12x4096_float32) -> float 预测年龄年。
  - SyntheticFeaturePredictor：确定性假预测器，由波形已知特征算出
    一个数（DII 均值×a + DII 峰峰值×b + 常数），用于合成测试，
    预期年龄可手算。
  - LimaPredictor：真实实现的占位接口——本目录没有权重、本机没有
    torch，构造即抛 PredictorUnavailable（不静默降级）。真实运行时
    沿用 docs/ref_scripts/ecg_pipeline.py 的加载方式（Lima ResNet1d、
    严格加载、评估模式、禁梯度、关 TF32 与 cuDNN benchmark、种子 0）。
"""
from __future__ import annotations

import numpy as np
from scipy.signal import resample_poly


class PredictorUnavailable(Exception):
    """真实权重/依赖在本目录不存在：不运行、不降级。"""


def preprocess_lima(x_mV, fs, names, spec):
    """冻结预处理：400 Hz / 4096 / scale=2 / 不截去基线。

    x_mV: (n_leads, n_samples) 物理 mV；names 已映射 DI..V6。
    返回 (12, 4096) float32，导联顺序 = spec.leads.required。
    """
    pp = spec["preprocessing"]
    leads = spec["leads"]["required"]
    x = np.asarray(x_mV, dtype=np.float64)
    if x.shape[0] != len(names):
        raise ValueError("x rows != number of lead names")
    name_to_idx = {n: i for i, n in enumerate(names)}
    # 第一阶段主预处理第 3 条（use_all_leads=True）：
    # 无条件由 I、II 重建 III、AVR、AVL、AVF，胸导联按标签重排。
    want = {}
    if "DI" in name_to_idx:
        want["DI"] = x[name_to_idx["DI"]]
    if "DII" in name_to_idx:
        want["DII"] = x[name_to_idx["DII"]]
    if pp.get("use_all_leads", True) and "DI" in want and "DII" in want:
        want["DIII"] = want["DII"] - want["DI"]
        want["AVR"] = -(want["DI"] + want["DII"]) / 2.0
        want["AVL"] = want["DI"] - want["DII"] / 2.0
        want["AVF"] = want["DII"] - want["DI"] / 2.0
    else:
        for limb in ("DIII", "AVR", "AVL", "AVF"):
            if limb in name_to_idx:
                want[limb] = x[name_to_idx[limb]]
    for v in ("V1", "V2", "V3", "V4", "V5", "V6"):
        if v in name_to_idx:
            want[v] = x[name_to_idx[v]]
    missing = [l for l in leads if l not in want]
    if missing:
        raise ValueError(f"cannot build required leads {missing}")
    mat = np.stack([want[l] for l in leads])          # (12, n)
    # 重采样 1000 -> 400（规格固定）
    if fs != pp["new_freq"]:
        gcd = int(np.gcd(int(fs), int(pp["new_freq"])))
        up, down = int(pp["new_freq"]) // gcd, int(fs) // gcd
        mat = resample_poly(mat, up, down, axis=1)
    # 居中补零/截断到 4096
    new_len = int(pp["new_len"])
    n = mat.shape[1]
    out = np.zeros((len(leads), new_len), dtype=np.float64)
    if n >= new_len:
        start = (n - new_len) // 2
        out = mat[:, start:start + new_len]
    else:
        pad = (new_len - n) // 2
        out[:, pad:pad + n] = mat
    out = out * float(pp["scale"])
    if not np.isfinite(out).all():
        raise ValueError("nonfinite after preprocessing")
    return out.astype(np.float32)


class SyntheticFeaturePredictor:
    """确定性假预测器：age = a*mean(lead_DII) + b*ptp(lead_DII) + c。

    只对预处理后的 (12,4096) 输入工作；每个测试的预期年龄可手算。
    """

    def __init__(self, a=0.0, b=1.0, c=0.0):
        self.a, self.b, self.c = float(a), float(b), float(c)

    def predict(self, x):
        x = np.asarray(x)
        lead = x[1]  # DII
        return self.a * float(np.mean(lead)) + \
            self.b * float(np.ptp(lead)) + self.c


class LimaPredictor:
    """真实 Lima 2021 ResNet1d 预测器（沿用 docs/ref_scripts/ecg_pipeline.py）。

    需要：weights_dir（含 config.json 与 model.pth）、model_source（resnet.py）、
    以及已安装的 torch；缺任一项立即抛 PredictorUnavailable，绝不降级到合成预测器。
    """

    def __init__(self, weights_dir=None, model_source=None,
                 expected_hashes=None, preverified_bundle=None):
        import importlib.util
        import io
        import json
        import sys
        import types
        from pathlib import Path
        from . import gate as gate_mod

        if preverified_bundle is not None:
            (self.model_artifacts, src_path, src_bytes,
             cfg_bytes, pth_bytes) = preverified_bundle
            src_path = Path(src_path).resolve()
        else:
            if not weights_dir or not Path(weights_dir).is_dir():
                raise PredictorUnavailable(
                    f"Lima weights_dir unavailable: {weights_dir!r}")
            folder = Path(weights_dir)
            cfg_path = folder / "config.json"
            pth_path = folder / "model.pth"
            if not cfg_path.is_file() or not pth_path.is_file():
                raise PredictorUnavailable(
                    f"missing config.json or model.pth in {folder}")
            src_path = Path(model_source) if model_source else (
                folder.parent.parent / "source" / "resnet.py")
            if not src_path.is_file():
                raise PredictorUnavailable(
                    f"missing Lima resnet.py source at {src_path}")
            # 读入并核对三项 SHA-256，后续编译与加载一律使用同一份已核验字节
            (self.model_artifacts, src_path, src_bytes,
             cfg_bytes, pth_bytes) = gate_mod.load_and_verify_model_bytes(
                folder, src_path, expected_hashes)

        if importlib.util.find_spec("torch") is None:
            raise PredictorUnavailable("torch is not installed")

        import torch
        torch.set_num_threads(4)
        torch.manual_seed(0)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            cfg = json.loads(cfg_bytes.decode("utf-8"))
        except Exception as exc:
            raise gate_mod.GateRejection(
                gate_mod.E_BAD_FIELD, f"unreadable model config.json: {exc}")
        if not isinstance(cfg, dict) or not cfg:
            raise gate_mod.GateRejection(
                gate_mod.E_BAD_FIELD, "model config.json must be a non-empty JSON object")

        # 不继承本模块的 `from __future__ import annotations` 标志：模型源码
        # 里的 @dataclass 等需要按源码自身语义解析注解；执行期间把临时模块
        # 登记进 sys.modules，dataclass 处理才能查到所属模块的 __dict__。
        code_obj = compile(src_bytes, str(src_path), "exec",
                           dont_inherit=True)
        module = types.ModuleType("lima_official_resnet")
        module.__file__ = str(src_path)
        sys.modules[module.__name__] = module
        try:
            exec(code_obj, module.__dict__)
        except Exception:
            if sys.modules.get(module.__name__) is module:
                del sys.modules[module.__name__]
            raise

        model = module.ResNet1d(
            input_dim=(12, cfg["seq_length"]),
            blocks_dim=list(zip(cfg["net_filter_size"], cfg["net_seq_lengh"])),
            n_classes=1,
            kernel_size=cfg["kernel_size"],
            dropout_rate=cfg["dropout_rate"],
        )
        ckpt = torch.load(io.BytesIO(pth_bytes), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        self.model = model.to(self.device).eval()
        self._torch = torch

    def predict(self, x) -> float:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        with self._torch.inference_mode():
            t = self._torch.as_tensor(arr, dtype=self._torch.float32,
                                      device=self.device)
            out = self.model(t).cpu().numpy().reshape(-1)
        return float(out[0])
