"""GitHub Releases 기반 업데이트 확인. 표준 라이브러리만 사용한다."""
from __future__ import annotations

import http.client
import json
import re
import threading
import time
import urllib.request
from typing import NamedTuple
from urllib.parse import quote

REPO = "Tenuto0/BRIR-Modifier"
RELEASES_API = f"https://api.github.com/repos/{REPO}/releases?per_page=100"
RELEASES_URL = f"https://github.com/{REPO}/releases"
TIMEOUT_S = 5.0
COOLDOWN_S = 30.0
MAX_RESPONSE_BYTES = 2 * 1024 * 1024

VERSION_PATTERN = (r"v?([0-9]{1,9})\.([0-9]{1,9})\.([0-9]{1,9})"
                   r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?")


class Version(NamedTuple):
    key: tuple
    normalized: str
    is_prerelease: bool


def parse_version(text):
    """SemVer 문자열을 해석한다. 해석할 수 없으면 None."""
    if not isinstance(text, str):
        return None
    match = re.fullmatch(VERSION_PATTERN, text.strip())
    if not match:
        return None
    major, minor, patch = (int(part) for part in match.group(1, 2, 3))
    pre = match.group(4)
    try:  # 지나치게 긴 숫자 식별자는 int()가 거부한다
        pre_tuple = () if pre is None else tuple(
            (0, int(part), "") if re.fullmatch(r"[0-9]+", part) else (1, 0, part) for part in pre.split("."))
    except ValueError:
        return None
    key = (major, minor, patch, 1 if pre is None else 0, pre_tuple)
    normalized = f"{major}.{minor}.{patch}" + (f"-{pre}" if pre else "")
    return Version(key, normalized, pre is not None)


def fetch_releases():
    request = urllib.request.Request(
        RELEASES_API, headers={"User-Agent": "BRIR-Modifier", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as resp:
        raw = resp.read(MAX_RESPONSE_BYTES + 1)
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ValueError("응답이 너무 큽니다")
    return json.loads(raw.decode("utf-8"))


class UpdateChecker:
    """성공한 결과만 캐시한다. force는 COOLDOWN_S가 지난 뒤에만 다시 조회한다."""

    def __init__(self, current_version, fetcher=None):
        self._current = current_version
        self._fetcher = fetcher or fetch_releases
        self._lock = threading.Lock()
        self._cache = None
        self._cached_monotonic = 0.0

    def check(self, force=False):
        current = parse_version(self._current)
        if current is None:
            return self._failure("현재 버전을 해석할 수 없습니다")
        with self._lock:
            if self._cache is not None:
                if not force or time.monotonic() - self._cached_monotonic < COOLDOWN_S:
                    return dict(self._cache)
            try:
                result = self._evaluate(self._fetcher(), current)
            except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, AttributeError,
                    RecursionError):
                return self._failure("업데이트를 확인할 수 없습니다")
            self._cache = result
            self._cached_monotonic = time.monotonic()
            return dict(result)

    def _evaluate(self, items, current):
        if not isinstance(items, list):
            raise ValueError("릴리스 목록 형식이 올바르지 않습니다")
        best, best_url = None, RELEASES_URL
        for item in items:
            if not isinstance(item, dict) or item.get("draft") is True:
                continue
            tag = item.get("tag_name")
            parsed = parse_version(tag)
            if parsed is None:
                continue
            if not current.is_prerelease and (item.get("prerelease") is True or parsed.is_prerelease):
                continue
            if best is None or parsed.key > best.key:
                # API의 html_url은 믿지 않고 검증한 태그로 주소를 만든다
                best, best_url = parsed, f"{RELEASES_URL}/tag/{quote(tag.strip(), safe='')}"
        return {
            "status": "available" if best is not None and best.key > current.key else "up_to_date",
            "current_version": self._current,
            "latest_version": best.normalized if best else None,
            "release_url": best_url,
            "checked_at": time.time(),
            "error": None,
        }

    def _failure(self, message):
        return {"status": "error", "current_version": self._current, "latest_version": None,
                "release_url": RELEASES_URL, "checked_at": time.time(), "error": message}
