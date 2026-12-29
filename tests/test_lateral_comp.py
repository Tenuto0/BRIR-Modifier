"""가까운 귀 DRR 보정(side_comp, front_comp) 테스트. 사용: pytest -q tests/test_lateral_comp.py

기준 IR과 변경 전 해시는 읽기만 하며, 파일이 없으면 해당 테스트를 건너뛴다(환경 변수로 경로 변경 가능).
"""
import dataclasses
import functools
import hashlib
import json
import os
import sys

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_universal as tu  # noqa: E402  (패키지 경로 설정과 합성 BRIR 생성기)
from brir_modifier import acoustics, core, layouts, verify  # noqa: E402

REF_INPUT = os.environ.get("BRIR_REF_INPUT", r"C:\Users\yeul\Documents\AtmosProject\Atmos-BRIR\20261220 9.1.4.wav")
HASHES = os.environ.get("BRIR_PRE_CHANGE_HASHES", os.path.join(
    os.path.expanduser("~"), ".gemini", "antigravity", "brain", "d2bed4ef-1e67-4f00-a760-7745f2cc0212",
    "scratch", "pre_change_hashes.json"))
ROOM = acoustics.design_room(25.0, 25.0, 11.0, 8.2, 0.75)["values"]
COMP = {"side_comp": 1.0, "front_comp": 0.5}
WORKERS = core.recommended_workers()
SOURCES = ("synthetic", "reference")


@functools.lru_cache(maxsize=None)
def reference():
    if not os.path.isfile(REF_INPUT):
        pytest.skip(f"기준 IR 없음: {REF_INPUT}")
    return sf.read(REF_INPUT, dtype="float64", always_2d=True)[0]


@functools.lru_cache(maxsize=None)
def synthetic():
    # 무향 5.1: 잔향 잡음을 넣은 합성 IR은 이 방 설정에서 보정 없이도 c80_4k, low_ratio가 미달이다
    layout = layouts.BUILTIN_LAYOUTS["5.1-12ch"]
    return tu.prepare_core(tu.make_brir(layout), tu.FS, layout)


@functools.lru_cache(maxsize=None)
def rendered(source, low_ild=False, comp=False):
    """design_room 설정의 (result, verification). comp면 보정을 켠다."""
    cfg = core.ShapeConfig(workers=WORKERS, low_ild=low_ild, **ROOM, **(COMP if comp else {}))
    if source == "reference":
        result = core.run_core(reference(), config=cfg)
    else:
        result = tu.run_prepared(synthetic(), cfg)
    return result, verify.verify(result)


def test_config_and_helpers():
    default = core.ShapeConfig()
    assert (default.side_comp, default.front_comp) == (0.0, 0.0) and not default.is_extended
    for key in ("side_comp", "front_comp"):
        assert key in core.SHAPE_KEYS
        cfg = core.ShapeConfig(**{key: 0.05})
        assert cfg.is_extended and not cfg.is_default_profile
        for bad in (-0.01, 1.01):
            with pytest.raises(ValueError):
                core.ShapeConfig(**{key: bad})
    trans = core.solve_transition(default.early_db, default.late_db, default)
    assert core.scale_transition(trans, 0.0) is trans
    assert core.channel_targets_for(default, 0.0) == core.channel_targets(default)
    raised = core.scale_transition(trans, 2.0)
    assert raised["env_early_amp"] is trans["env_early_amp"]
    np.testing.assert_allclose(raised["P_target"], trans["P_target"] * core.lin(2.0))
    got, base = core.channel_targets_for(default, 2.0), core.channel_targets(default)
    for key in ("E", "T_tail", "low"):
        assert got[key] == pytest.approx(base[key] * core.lin(2.0))


@pytest.mark.parametrize("name,values", [("default", {}), ("room_25x25x11_82_075", ROOM)])
def test_zero_comp_is_bit_identical(name, values):
    if not os.path.isfile(HASHES):
        pytest.skip(f"변경 전 해시 없음: {HASHES}")
    with open(HASHES, encoding="utf-8") as fh:
        want = json.load(fh)[name]
    result = core.run_core(reference(), config=core.ShapeConfig(workers=WORKERS, side_comp=0.0, front_comp=0.0,
                                                                **values))
    assert hashlib.sha256(result.out_f32.tobytes()).hexdigest() == want["sha256_f32"]
    assert set(result.channel_delta_db.values()) == {0.0}
    assert set(result.channel_scale.values()) == {1.0}


@pytest.mark.parametrize("source", SOURCES)
def test_direct_preserved_is_bit_exact(source):
    result, verification = rendered(source, comp=True)
    scaled = [c for c in result.plan.active if result.channel_scale[c] != 1.0]
    assert scaled, "보정된 채널이 없음"
    assert verification["checks"]["invariant"]["direct_preserved"]
    c = scaled[0]
    broken = result.out_f32.copy()
    broken[result.t0s[c], result.plan.spk[c].left_idx] += 1e-5
    again = verify.verify(dataclasses.replace(result, out_f32=broken))
    assert again["checks"]["invariant"]["direct_preserved"] is False


@pytest.mark.parametrize("low_ild", [False, True])
@pytest.mark.parametrize("source", SOURCES)
def test_compensation_targets(source, low_ild):
    base, base_verification = rendered(source, low_ild)
    result, verification = rendered(source, low_ild, comp=True)
    assert base_verification["passed"], base_verification["failures"]
    assert verification["passed"], verification["failures"]
    # synthetic 초기반사나 DRR 변화가 큰 입력은 두 항목이 advisory에 들어간다
    checks = {**verification["checks"]["advisory"], **verification["checks"]["target"]}
    assert checks["spectrum_63_200"] is True and checks["tot_ild_pair"] is True
    for left, right in result.plan.lr_pairs:
        assert result.channel_scale[left] == result.channel_scale[right]
        assert result.channel_delta_db[left] == result.channel_delta_db[right]
    assert any(result.channel_delta_db.values())

    errors = {}
    for c in result.plan.active:
        now, old = verification["channels"][c], base_verification["channels"][c]
        drr = now["drr_db"] - old["drr_db"] + result.channel_delta_db[c]
        balance = (now["e_early_db"] - now["e_late_db"]) - (old["e_early_db"] - old["e_late_db"])
        if abs(drr) > 0.3 or abs(balance) > 0.2:
            errors[c] = (round(drr, 3), round(balance, 3))
    assert not errors, f"(DRR 오차, 초기-후기 오차) dB: {errors}"


@pytest.mark.parametrize("low_ild", [False, True])
@pytest.mark.parametrize("source", SOURCES)
def test_compensation_keeps_k_loudness(source, low_ild):
    """s_c가 맞추는 500~2000Hz 총에너지는 ±0.25dB, K-가중 음량은 ±0.75dB.

    K-가중은 2kHz 위의 비중이 커서 더 벗어난다. 기준 IR의 WL/WR -0.56/-0.66dB는 실청에서 수용했다.
    """
    base = rendered(source, low_ild)[0]
    result = rendered(source, low_ild, comp=True)[0]
    mid, k_weighted = {}, {}
    for c in result.plan.active:
        now, old = (r.plan.pair(r.out_f32.astype(np.float64), c) for r in (result, base))
        mid[c] = round(float(10 * np.log10(np.sum(core.bp(now, "mid") ** 2) / np.sum(core.bp(old, "mid") ** 2))), 3)
        k_weighted[c] = round(float(10 * np.log10(verify._k_energy(now) / verify._k_energy(old))), 3)
    assert all(abs(v) <= 0.25 for v in mid.values()), f"채널별 500~2000Hz 총에너지 변화(dB): {mid}"
    assert all(abs(v) <= 0.75 for v in k_weighted.values()), f"채널별 K-가중 음량 변화(dB): {k_weighted}"


def test_workers_do_not_change_output():
    def run(workers):
        cfg = core.ShapeConfig(workers=workers, seed_pool=2, early_ap_seed_pool=3, early_control_count=20,
                               **ROOM, **COMP)
        return tu.run_prepared(synthetic(), cfg)

    serial, parallel = run(1), run(2)
    assert any(serial.channel_delta_db.values())
    assert np.array_equal(serial.out_f64, parallel.out_f64)
