# 环境记录（p01b 第二阶段）

## 重跑全部测试的一条命令

在本目录（`D:/agy-iso/p01b-ecg`）下，从删掉 `__pycache__` / `.pytest_cache` 的干净状态：

```powershell
py -3.12 -I -m pytest analysis/tests -q -p no:cacheprovider
py -3.12 -I -X utf8 -m pytest analysis/tests -q -p no:cacheprovider
```

两种方式的完整输出已存：`analysis/TEST_OUTPUT_default.txt`、`analysis/TEST_OUTPUT_utf8.txt`（0 跳过，通过数相同）。

## 签发验收记录（`acceptance.json`，含 `--code-files` 生成方式）

在代码目录（`D:/agy-iso/p01b-ecg`）下，先跑全量测试产出 JUnit XML，再按 `analysis/spec.json` 的 `required_code_files` 现场生成 `--code-files`（分号分隔的 `相对路径=64位小写SHA-256` 对），最后调用 `analysis.acceptance` 签发验收记录（省略 `--code-files` 会以退出码 8 / `E_CODE_FILES` 拒绝）。

**必需测试清单来源与存放要求**：
- **正式签发**：必须使用**经作者批准、独立冻结的登记后测试清单**。该清单由登记后修复交付的候选清单经作者核验、批准后独立冻结，存放于**项目外信任根 `D:/论文/work/trust-roots/p01b-ecg/`**（例如 `D:/论文/work/trust-roots/p01b-ecg/required_tests_postreg_fix2.json`），不得由当次运行临时生成。
- **保留第 5 版原 216 项清单不动**：第 5 版封存的原 216 项清单（`D:/论文/work/trust-roots/p01b-ecg/required_tests.json`）保持原样不改；将包含登记后新增回归测试的全量 JUnit XML 直接配给该 216 项原清单会因 nodeid 集合不精确相等而报 `E_NODEID_SET`（退出码 5）。
- **候选清单仅用于临时演练**：工作区生成的候选清单（如 `work/postreg-fix2/required_tests.candidate.json`）**只用于离线临时演练**（签发临时演练回执），未经批准独立冻结并放入项目外信任根 `D:/论文/work/trust-roots/p01b-ecg/` 前，不得用于正式签发。

```powershell
# 1. 运行全量必需测试并写出 junit.xml（写到代码目录外的系统临时目录）
$env:PYTHONDONTWRITEBYTECODE = "1"
python -I -B -X utf8 -m pytest analysis/tests -q -p no:cacheprovider --junitxml "$env:TEMP\p01b_junit.xml"

# 2. 按 analysis/spec.json 的 required_code_files 生成 --code-files 参数串
$codeFiles = python -I -B -X utf8 -c "import hashlib,json,pathlib; spec=json.loads(pathlib.Path('analysis/spec.json').read_text(encoding='utf-8')); print(';'.join(f'{r}={hashlib.sha256(pathlib.Path(r).read_bytes()).hexdigest()}' for r in spec['required_code_files']))"

# 3. 签发验收记录：
#    - 正式签发：--required-tests 指向项目外信任根 D:/论文/work/trust-roots/p01b-ecg/ 下经批准独立冻结的登记后测试清单（原 216 项清单保留不动）
#    - 临时演练：--required-tests 可指向工作区候选清单（如 work/postreg-fix4/required_tests.candidate.json，本轮 240 项），仅产出临时演练回执
python -I -B -X utf8 -c "import sys,runpy;sys.path.insert(0,'.');runpy.run_module('analysis.acceptance',run_name='__main__')" `
    --required-tests "D:/论文/work/trust-roots/p01b-ecg/<经批准冻结的登记后测试清单.json>" `
    --junitxml "$env:TEMP\p01b_junit.xml" `
    --out "$env:TEMP\acceptance.json" `
    --code-files "$codeFiles"
```

## 实际运行版本（本机实测，2026-11-24）

| 依赖 | 版本 | 许可 |
|---|---|---|
| Python | 3.12.10 (MSC v.1943 64 bit) | PSF License |
| numpy | 2.3.5 | BSD-3-Clause |
| pandas | 2.3.3 | BSD-3-Clause |
| scipy | 1.17.1 | BSD-3-Clause |
| pytest | 9.1.1 | MIT |

许可以各项目发行版的 LICENSE 文本为准（此处按各包 `METADATA` 登记的 SPDX 标识抄录）。

## 合成测试用的额外说明

- 假预测器 `SyntheticFeaturePredictor`：`age = a·mean(DII) + b·ptp(DII) + c`，确定性、可手算。
- 合成波形：小尺寸（200 Hz/200 点）用于名单与闸门测试，全尺寸（1000 Hz/10000 点）仅解码已知答案测试。
- 真实模式引用链（`request_grant`）核对 `python/numpy/pandas/scipy` 实际版本与放行记录登记版本一致。

## 真实运行还需要、本目录没有的东西

- **模型权重**：Lima 2021（Zenodo 4892365 v1.0.0 `model.zip`，官方 MD5 `00aad2c0341942837019086cf5d94cd5`）。本目录没有；`LimaPredictor` 构造即抛 `PredictorUnavailable`。
- **torch**：推理依赖 PyTorch（本机未装）。真实推理沿用 `docs/ref_scripts/ecg_pipeline.py` 的加载方式（严格加载、评估模式、禁梯度、关 TF32/cuDNN benchmark、种子 0）。
- **wfdb**：不需要。解码器已用 numpy 自实现 WFDB 头文件/数据解码（fmt 16/32），不依赖 wfdb 包；真实发布文件走同一条解码路径。
- **真实数据**：ECGDMMLD / ECGCIPA 临床表（含间期列）、RECORDS、发布者 SHA256SUMS、`.hea/.dat` 波形库。本目录刻意没有。
- **放行链文件**：`prereg_seal.json`、`release.json`（放行记录）、验收记录、冻结输入清单、根摘要文件。信任根由作者保存在本目录之外（合同八）。
- **GPU/CUDA**：可选。配置见 `ecg_pipeline.configure()`（CUDA 可用则使用，否则 CPU）；本目录不含 GPU 设置。
- **作者 ecgprep 预处理源**：`antonior92/ecg-preprocessing` 固定提交 `439bc1ba…`（本目录没有；`preprocess_lima` 在合成路径里是重实现的等价预处理，真实路径应切到官方实现并在封存时冻结其哈希）。

## 作者准备 `release.json` 放行记录的模型摘要步骤

正式入口 `age_inference`（`--real`）强制校验 `release.json` 顶层的 `approved_model_artifacts` 字典（缺项或任一摘要不符均以 `10 / E_MODEL_HASH` 拒绝），并直接使用同一份已核过摘要的文件字节编译执行模型与加载检查点。准备放行记录时须按以下步骤计算并填入真实 SHA-256（不得使用重复字符占位）：

1. **`approved_model_artifacts` 三项必填字段及对应文件**：
   - `model_source_sha256`：模型网络结构源码 `resnet.py`（即 `--model-source` 指定的文件，未传时默认为 `<weights_dir>/../../source/resnet.py`）的原始字节 SHA-256；
   - `model_config_sha256`：模型权重目录下 `<weights_dir>/config.json` 的原始字节 SHA-256；
   - `model_checkpoint_sha256`：模型权重目录下 `<weights_dir>/model.pth` 的原始字节 SHA-256。

2. **逐文件计算 64 位小写十六进制 SHA-256 的命令**：

```powershell
py -3.12 -I -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" <文件路径>
```

例如：

```powershell
py -3.12 -I -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" path/to/source/resnet.py
py -3.12 -I -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" path/to/weights/model/config.json
py -3.12 -I -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" path/to/weights/model/model.pth
```

3. **写入 `release.json` 顶层的示例片段**（替换 `<...>` 为上一步实测输出，随后用同一命令对 `release.json` 重算摘要写入本目录之外的 `root_digest.txt`）：

```json
{
  "run_id": "formal-phase2-run-1",
  "prereg_seal_file": "...",
  "prereg_seal_sha256": "...",
  "acceptance_file": "...",
  "acceptance_sha256": "...",
  "input_manifest_file": "...",
  "input_manifest_sha256": "...",
  "granted_stages": ["roster", "qt_gate", "age_inference", "analyze"],
  "pending_items": [],
  "approved_code_files": { "...": "..." },
  "approved_dep_versions": {
    "python": "3.12.10",
    "numpy": "2.3.5",
    "pandas": "2.3.3",
    "scipy": "1.17.1"
  },
  "approved_model_artifacts": {
    "model_source_sha256": "<resnet.py 实测 64 位 SHA-256>",
    "model_config_sha256": "<config.json 实测 64 位 SHA-256>",
    "model_checkpoint_sha256": "<model.pth 实测 64 位 SHA-256>"
  }
}
```


## 输入清单文件名（条目 7a 操作说明）

正式模式的输入清单 `input_manifest.json` 的每个 `role` 必须使用规格
`inputs.manifest_entry_filenames` 登记的固定基本文件名（角色-文件名一一对应，
角色为目录前缀亦可，但基本文件名必须精确一致）：

| role | 基本文件名 |
|---|---|
| ecgdmmld_clinical | ecgdmmld_clinical.csv |
| ecgdmmld_records | ecgdmmld_records.csv |
| ecgdmmld_sha256sums | ecgdmmld_sha256sums.txt |
| ecgcipa_adeg | ecgcipa_adeg.csv |
| ecgcipa_adsl | ecgcipa_adsl.csv |
| ecgcipa_records | ecgcipa_records.csv |
| ecgcipa_sha256sums | ecgcipa_sha256sums.txt |
| spec_copy | spec_copy.json |

准备 `--input-root` 下的冻结规格副本 `spec_copy.json` 时，**必须直接取用第 5 版封存副本 `phase2/seal-final/p01b/spec_copy/spec_copy.json`**（即 `D:/论文/work/directions/16-ecg-age/phase2/seal-final/p01b/spec_copy/spec_copy.json`），**不得复制现行 `analysis/spec.json`**（登记后修复已在 `analysis/spec.json` 中追加新测试文件登记，字节数与 SHA-256 已改变，复制现行文件会被 `E_MANIFEST_INPUT` 拒绝）。保留现有摘要与字节数检查：清单登记的 `sha256`/`bytes` 必须与实际文件完全一致，基本文件名不符会被 `E_MANIFEST_ENTRY` 拒绝。

闸门内置登记适配器 `analysis.gate.adapt_sealed_manifest`：既兼容既有原生格式
（`inputs[].file`），也直接支持封存冻结清单格式（`entries[].filename` +
`source_path`，不改动原封存清单），逐项绑定封存角色、来源、运行文件名、
字节数与 SHA-256，任一项缺失或不一致一律拒绝。

## 作者预处理与复现回执（条目 8 放行准备）

正式 `age_inference`（`--real`）在首次年龄推理前要求放行清单
`release.json` 顶层 `approved_preprocess` 登记两个经摘要绑定的文件，
缺失或复现回执未通过 `<0.02` 门槛一律暂停（`10 / E_PREPROCESS`），
不退回本地重实现。正式运行前须放入这两个文件：

1. `preprocess_file`：固定版作者预处理源码 `ecgprep/preprocess.py`
   （必须含可调用的 `preprocess_ecg`），其 SHA-256 填 `preprocess_sha256`；
2. `reproduction_receipt_file`：作者标准答案检查复现回执 JSON，须含
   `lima_validation_max_absolute_error < 0.02`、且 `model_artifacts`
   与 `preprocess_sha256` 分别绑定当前模型三项摘要与上述预处理摘要；
   该文件 SHA-256 填 `reproduction_receipt_sha256`。

`approved_preprocess` 示例字段：

```json
"approved_preprocess": {
  "preprocess_file": "path/to/ecgprep/preprocess.py",
  "preprocess_sha256": "<preprocess.py 实测 64 位 SHA-256>",
  "reproduction_receipt_file": "path/to/model_reproduction.json",
  "reproduction_receipt_sha256": "<model_reproduction.json 实测 64 位 SHA-256>"
}
```
