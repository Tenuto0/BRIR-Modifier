"""공간 프로필 프리셋은 제거했다. 목록은 비어 있고 기본값은 core.ShapeConfig가 정한다."""
from __future__ import annotations

from . import core

PROFILES = ()
SHAPE_KEYS = core.SHAPE_KEYS


def list_profiles():
    return []


def profile_ids():
    return []


def get_profile(profile_id):
    raise ValueError(f"알 수 없는 프로필: {profile_id} (공간 프로필은 제거되었습니다)")
