"""공간/음향 프로필 목록. CLI(--profile)와 GUI 카드가 함께 쓰는 단일 출처다.

config는 ShapeConfig의 음향 필드만 담는다. room_size, distance, reverb_time은 조회할 때 acoustics 모델로 채운다. 시드와 workers 같은 계산 설정은 프로필이 바꾸지 않는다.
"""
from __future__ import annotations

import copy
import functools

PROFILES = (
    {
        "id": "default",
        "name": "Medium Hall",
        "note": "등가 모델 추정치(1:1:0.4 형상, Q=2.5, Lindau 혼합 시간 + Eyring 흡음) · 실측 공간이 아님",
        "config": {
            "early_db": -5.0, "late_db": -6.0, "low_rel_db": -12.0,
            "plateau_ms": 200.0, "decay_t": 0.72,
            "itdg_ms": 20.0, "early_end_ms": 50.0, "buildup_end_ms": 0.0,
            "air_start_hz": 4000.0, "air_max_db": 0.0, "early_peak_rel_db": -8.5, "freq_decay": 1.0,
        },
    },
    {
        "id": "large_hall_5m",
        "name": "Large Hall",
        "note": "Test 3 기준 · 등가 모델 추정치(1:1:0.4 형상, Q=2.5, Lindau 혼합 시간 + Eyring 흡음) · 실측 공간이 아님",
        "config": {
            "early_db": -3.5, "late_db": -5.6, "low_rel_db": -12.0,
            "plateau_ms": 200.0, "decay_t": 0.72,
            "itdg_ms": 22.0, "early_end_ms": 60.0, "buildup_end_ms": 50.0,
            "air_start_hz": 4000.0, "air_max_db": -3.0, "early_peak_rel_db": -8.0, "freq_decay": 1.0,
        },
    },
    {
        "id": "large_theater",
        "name": "Large Theater",
        "note": "흡음이 잘 된 대형 시어터 지향 · 등가 모델 추정치(1:1:0.4 형상, Q=2.5, Lindau 혼합 시간 + Eyring 흡음) · 실청 승인 기준 아님",
        "config": {
            "early_db": -5.0, "late_db": -7.0, "low_rel_db": -12.0,
            "plateau_ms": 170.0, "decay_t": 0.72,
            "itdg_ms": 22.0, "early_end_ms": 60.0, "buildup_end_ms": 50.0,
            "air_start_hz": 4000.0, "air_max_db": -3.0, "early_peak_rel_db": -8.0, "freq_decay": 1.0,
        },
    },
)

SHAPE_KEYS = tuple(PROFILES[0]["config"])


@functools.lru_cache(maxsize=None)
def _summary(profile_id):
    """카드에 쓰는 공간 문구. 임포트 비용이 없게 처음 조회할 때만 전이 비율을 푼다."""
    from . import acoustics, core

    cfg = core.ShapeConfig(**next(p["config"] for p in PROFILES if p["id"] == profile_id))
    trans = core.solve_transition(cfg.early_db, cfg.late_db, cfg)
    return acoustics.format_room_summary(acoustics.estimate_room(cfg, trans))


def _enrich(profile):
    out = copy.deepcopy(profile)
    out.update(_summary(profile["id"]))
    return out


def list_profiles():
    """순서를 유지한 사본 목록(JSON 직렬화 가능)."""
    return [_enrich(p) for p in PROFILES]


def profile_ids():
    return [p["id"] for p in PROFILES]


def get_profile(profile_id):
    for profile in PROFILES:
        if profile["id"] == profile_id:
            return _enrich(profile)
    raise ValueError(f"알 수 없는 프로필: {profile_id} (사용 가능: {', '.join(profile_ids())})")
