"""解码器已知答案测试（§3.4、§3.7“算法正确性”）。

两种编码各一条已知答案记录；单位错误与导联错误的负对照；
未支持编码停止。全部预期由手算/规格给出。
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import decode, synth
from analysis.decode import DecodeError


def _signal(n_sig=12, sig_len=10000, amp=0.5, dc=0.0, seed_t=1000.0):
    t = np.arange(sig_len) / seed_t
    return np.stack([
        dc + amp * np.sin(2 * np.pi * 1.1 * t + i * 0.31)
        for i in range(n_sig)])


def test_fmt16_known_answer():
    sig = _signal()
    hea, dat = synth.make_wfdb_record("r16", fmt="16", unit="mV",
                                    signal=sig, gain=1000.0)
    x, fs, names = decode.decode_record(hea, dat, expected_fs=1000.0,
                                        expected_len=10000)
    assert fs == 1000.0
    assert names == decode._REQUIRED_LEADS
    # int16 量化误差 <= 0.5 LSB = 0.5/gain mV
    assert np.max(np.abs(x - sig)) <= 0.5 / 1000.0 + 1e-12


def test_fmt32_uv_known_answer():
    sig = _signal(amp=0.3)
    hea, dat = synth.make_wfdb_record("r32", fmt="32", unit="uV",
                                      signal=sig, gain=1000.0)
    x, fs, names = decode.decode_record(hea, dat, expected_fs=1000.0,
                                        expected_len=10000)
    assert np.max(np.abs(x - sig)) <= 0.5 / 1000.0 / 1000.0 * 1.5 + 1e-12


def test_unit_error_negative_control():
    """头文件写 µV 但数据按 mV 尺度给 -> 物理解码差 1000 倍，必须报错
    （单位错误的负对照：解码按头文件执行，结果与已知答案不符即检出问题）。
    """
    sig = _signal(amp=0.3)
    # 数据按 mV*gain 生成，头文件谎称单位是 uV
    gain = 1000.0
    digital = np.round(sig.T * gain).astype("<i4")
    leads = ["I", "II", "III", "AVR", "AVL", "AVF",
             "V1", "V2", "V3", "V4", "V5", "V6"]
    dat_name = "wrongu.dat"
    head = [f"wrongu 12 1000 10000"]
    for s in leads:
        head.append(f"{dat_name} 32 {gain:g}/uV 0 0 0 0 0 {s}")
    hea = ("\n".join(head) + "\n").encode("ascii")
    x, _, _ = decode.decode_record(hea, digital.tobytes())
    # 解码按头文件 µV 执行 -> 值差 1000 倍（说明单位声明会改变物理值，
    # 即“单位错误”在已知答案对照下可被发现）
    assert np.max(np.abs(x - sig)) > 0.1


def test_lead_label_error_negative_control():
    """导联标签错（缺 V6、多一个 II）-> 导联重复/缺失即停。"""
    leads = ["I", "II", "III", "AVR", "AVL", "AVF",
             "V1", "V2", "V3", "V4", "V5", "II"]
    sig = _signal()
    hea, dat = synth.make_wfdb_record("bad", fmt="16", unit="mV",
                                      signal=sig, leads=leads)
    with pytest.raises(DecodeError) as e:
        decode.decode_record(hea, dat)
    assert e.value.code == decode.E_DECODE_LEAD


def test_missing_lead_negative_control():
    leads = ["I", "II", "III", "AVR", "AVL", "AVF",
             "V1", "V2", "V3", "V4", "V5", "XX"]
    hea, dat = synth.make_wfdb_record("bad2", fmt="16", unit="mV",
                                      signal=_signal(), leads=leads)
    with pytest.raises(DecodeError) as e:
        decode.decode_record(hea, dat)
    assert e.value.code == decode.E_DECODE_LEAD


def test_unsupported_format_stops():
    leads = ["I"] * 1
    head = "u1 1 1000 100\nu1.dat 212 100/mV 0 0 0 0 I\n"
    with pytest.raises(DecodeError) as e:
        decode.decode_record(head.encode("ascii"), b"\x00" * 200)
    assert e.value.code == decode.E_DECODE_FMT


def test_length_mismatch_stops():
    sig = _signal()
    hea, dat = synth.make_wfdb_record("len", fmt="16", unit="mV",
                                      signal=sig)
    with pytest.raises(DecodeError) as e:
        decode.decode_record(hea, dat[:-4])  # 截短数据
    assert e.value.code == decode.E_DECODE_LENGTH


def test_fs_mismatch_stops():
    sig = _signal()
    hea, dat = synth.make_wfdb_record("fs", fmt="16", unit="mV",
                                      signal=sig)
    with pytest.raises(DecodeError) as e:
        decode.decode_record(hea, dat, expected_fs=500.0)
    assert e.value.code == decode.E_DECODE_SAMPLE


def test_unsupported_unit_stops():
    head = ("u2 1 1000 10\nu2.dat 16 100/furlong 0 0 0 0 I\n")
    with pytest.raises(DecodeError) as e:
        decode.decode_record(head.encode("ascii"), b"\x00" * 20)
    assert e.value.code == decode.E_DECODE_UNIT


def test_signal_qc_flat_lead_fails():
    x = _signal()
    x[3] = 0.0  # AVR 全平
    ok, reason = decode.signal_qc(x, 0.01, 20.0)
    assert ok is False and "flat" in reason


def test_signal_qc_amplitude_fails():
    x = _signal(amp=25.0)
    ok, reason = decode.signal_qc(x, 0.01, 20.0)
    assert ok is False and "amplitude" in reason


def test_signal_qc_normal_passes():
    ok, reason = decode.signal_qc(_signal(), 0.01, 20.0)
    assert ok is True
