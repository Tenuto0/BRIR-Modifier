"""공간/음향 프로필 목록. CLI(--profile)와 GUI 카드가 함께 쓰는 단일 출처다.

config는 ShapeConfig의 음향 필드만 담는다. 시드와 workers 같은 계산 설정은 프로필이 바꾸지 않는다.
"""
from __future__ import annotations

import copy

PROFILES = (
    {
        "id": "default",
        "name": "Medium Hall",
        "room_size": "12 × 12 × 5 m",
        "distance": "2.5 ~ 3.0 m",
        "reverb_time": "T60 0.86 s",
        "note": "등가 공간 추정치 · 잔향 시간은 기준 9.1.4 입력 실측(500 Hz~2 kHz, 13ch 평균)",
        "config": {
            "early_db": -5.0, "late_db": -6.0, "low_rel_db": -12.0,
            "plateau_ms": 200.0, "decay_t": 0.72,
            "itdg_ms": 20.0, "early_end_ms": 50.0, "buildup_end_ms": 0.0,
            "air_start_hz": 4000.0, "air_max_db": 0.0, "early_peak_rel_db": -8.5,
        },
    },
    {
        "id": "large_hall_5m",
        "name": "Large Hall",
        "room_size": "25 × 25 × 9 m",
        "distance": "약 5 m",
        "reverb_time": "T60 0.84 s",
        "note": "Test 3 기준 · 등가 공간 추정치 · 잔향 시간은 기준 9.1.4 입력 실측(500 Hz~2 kHz, 13ch 평균)",
        "config": {
            "early_db": -3.5, "late_db": -5.6, "low_rel_db": -12.0,
            "plateau_ms": 200.0, "decay_t": 0.72,
            "itdg_ms": 22.0, "early_end_ms": 60.0, "buildup_end_ms": 50.0,
            "air_start_hz": 4000.0, "air_max_db": -3.0, "early_peak_rel_db": -8.0,
        },
    },
    {
        "id": "large_theater",
        "name": "Large Theater",
        "room_size": "20 × 20 × 8 m",
        "distance": "3.0 ~ 4.0 m",
        "reverb_time": "T60 ~0.81 s",
        "note": "흡음이 잘 된 대형 시어터 · 등가 공간 및 잔향 시간 추정치(실청 승인 기준 아님)",
        "config": {
            "early_db": -5.0, "late_db": -7.0, "low_rel_db": -12.0,
            "plateau_ms": 170.0, "decay_t": 0.72,
            "itdg_ms": 22.0, "early_end_ms": 60.0, "buildup_end_ms": 50.0,
            "air_start_hz": 4000.0, "air_max_db": -3.0, "early_peak_rel_db": -8.0,
        },
    },
)

SHAPE_KEYS = tuple(PROFILES[0]["config"])


def list_profiles():
    """순서를 유지한 사본 목록(JSON 직렬화 가능)."""
    return copy.deepcopy(list(PROFILES))


def profile_ids():
    return [p["id"] for p in PROFILES]


def get_profile(profile_id):
    for profile in PROFILES:
        if profile["id"] == profile_id:
            return copy.deepcopy(profile)
    raise ValueError(f"알 수 없는 프로필: {profile_id} (사용 가능: {', '.join(profile_ids())})")
