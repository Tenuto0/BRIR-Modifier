"""스피커 배치(트랙 매핑), 사이드카, 트랙 뒤바뀜 검사, LFE 판정.

core를 import하지 않는다(core가 이 모듈을 import한다).
"""
from __future__ import annotations

import json
import os
import re
import zlib
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

ROLES = ("front", "center", "side_rear", "ceiling", "lfe")

# core.ORDER와 같은 순서여야 한다(시드 번호가 결과를 결정한다)
STANDARD_ORDER = ("FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR", "WL", "WR",
                  "TFL", "TFR", "TSL", "TSR", "TBL", "TBR")
SEED_ID_MAP = {name: i for i, name in enumerate(STANDARD_ORDER)}

DEFAULT_DIRS = {"FL": (-30, 0), "FR": (30, 0), "FC": (0, 0), "WL": (-60, 0), "WR": (60, 0),
                "SL": (-90, 0), "SR": (90, 0), "BL": (-135, 0), "BR": (135, 0),
                "TFL": (-45, 45), "TFR": (45, 45), "TSL": (-90, 45), "TSR": (90, 45),
                "TBL": (-135, 45), "TBR": (135, 45), "LFE": (0, 0)}

DEFAULT_ROLES = {"FL": "front", "FR": "front", "FC": "center", "LFE": "lfe",
                 "BL": "side_rear", "BR": "side_rear", "SL": "side_rear", "SR": "side_rear",
                 "WL": "side_rear", "WR": "side_rear",
                 "TFL": "ceiling", "TFR": "ceiling", "TSL": "ceiling", "TSR": "ceiling",
                 "TBL": "ceiling", "TBR": "ceiling"}

# HRTF 기저와 좌우 쌍의 표준 순서
PAIR_ORDER = (("FC",), ("FL", "FR"), ("WL", "WR"), ("SL", "SR"), ("BL", "BR"),
              ("TFL", "TFR"), ("TBL", "TBR"), ("TSL", "TSR"))

AUTO_LAYOUTS = {14: "hesuvi-14ch", 16: "omniphony-16ch", 30: "hesuvi-30ch", 32: "omniphony-32ch"}


@dataclass(frozen=True)
class Speaker:
    name: str
    left_idx: int
    right_idx: int
    az_deg: float
    el_deg: float
    role: str

    def __post_init__(self):
        if self.role not in ROLES:
            raise ValueError(f"{self.name}: role은 {ROLES} 중 하나여야 합니다: {self.role}")


def canonical_seed_id(name: str) -> int:
    """표준 이름은 core.ORDER의 번호, 그 밖의 이름은 CRC32 기반의 결정론적 번호."""
    if name in SEED_ID_MAP:
        return SEED_ID_MAP[name]
    return zlib.crc32(name.encode("utf-8")) % 1_000_000


def group_pairs(speakers):
    """비-LFE 스피커를 좌우 쌍(왼쪽, 오른쪽) 또는 단일 (스피커,)로 묶는다. 표준 순서가 먼저다."""
    rest = {sp.name: sp for sp in speakers if sp.role != "lfe"}
    groups = []
    for names in PAIR_ORDER:
        found = tuple(rest.pop(n) for n in names if n in rest)
        if found:
            groups.append(found)
    for name in list(rest):
        if name not in rest:
            continue
        sp = rest.pop(name)
        mirror = None
        if sp.az_deg % 180 != 0:
            mirror = next((o for o in rest.values()
                           if o.az_deg == -sp.az_deg and o.el_deg == sp.el_deg and o.role == sp.role), None)
        if mirror is None:
            groups.append((sp,))
        else:
            rest.pop(mirror.name)
            groups.append((sp, mirror) if sp.az_deg < 0 else (mirror, sp))
    return groups


@dataclass(frozen=True)
class LayoutSpec:
    name: str
    n_channels: int
    speakers: tuple
    channel_labels: tuple
    is_standard_omniphony: bool = False

    def active_speakers(self, x):
        """두 귀 모두 신호가 있는 비-LFE 스피커(시드 번호 순)."""
        out = []
        for sp in self.speakers:
            if sp.role == "lfe":
                continue
            left, right = bool(np.any(x[:, sp.left_idx])), bool(np.any(x[:, sp.right_idx]))
            if left != right:
                raise ValueError(f"{sp.name}: 한쪽 귀 트랙만 무음입니다. 트랙 매핑을 확인하세요")
            if left:
                out.append(sp)
        return sorted(out, key=lambda s: (canonical_seed_id(s.name), s.name))

    def lr_pairs(self):
        return [g for g in group_pairs(self.speakers) if len(g) == 2]

    def side_rear_pairs(self):
        return [g for g in self.lr_pairs() if g[0].role == "side_rear"]

    def ground_speakers(self):
        return [s for s in self.speakers if s.role not in ("ceiling", "lfe")]

    def ceiling_speakers(self):
        return [s for s in self.speakers if s.role == "ceiling"]

    def lfe_speaker(self):
        return next((s for s in self.speakers if s.role == "lfe"), None)

    def canonical_seed_id(self, name):
        return canonical_seed_id(name)

    def describe(self):
        return {"name": self.name, "n_channels": self.n_channels,
                "speakers": [{"name": s.name, "left": s.left_idx, "right": s.right_idx,
                              "az": s.az_deg, "el": s.el_deg, "role": s.role} for s in self.speakers]}


def _labels(speakers, n_channels):
    labels = ["UNUSED"] * n_channels
    for sp in speakers:
        labels[sp.left_idx] = f"{sp.name}-left"
        labels[sp.right_idx] = f"{sp.name}-right"
    return tuple(labels)


def make_speaker(name, left, right, az=None, el=None, role=None):
    d = DEFAULT_DIRS.get(name)
    if az is None:
        if d is None:
            raise ValueError(f"표준 이름이 아닌 스피커 {name}은(는) az가 필요합니다")
        az = d[0]
    if el is None:
        if d is None:
            raise ValueError(f"표준 이름이 아닌 스피커 {name}은(는) el이 필요합니다")
        el = d[1]
    if role is None:
        role = DEFAULT_ROLES.get(name)
        if role is None:
            raise ValueError(f"표준 이름이 아닌 스피커 {name}은(는) role이 필요합니다")
    az = (float(az) + 180.0) % 360.0 - 180.0
    return Speaker(name, int(left), int(right), az, float(el), role)


def make_layout(name, n_channels, speakers, is_standard_omniphony=False):
    speakers = tuple(speakers)
    used = [i for s in speakers for i in (s.left_idx, s.right_idx)]
    if len(set(used)) != len(used) or any(i < 0 or i >= n_channels for i in used):
        raise ValueError(f"{name}: 트랙 번호가 겹치거나 범위(0~{n_channels - 1})를 벗어납니다")
    if len({s.name for s in speakers}) != len(speakers):
        raise ValueError(f"{name}: 스피커 이름이 겹칩니다")
    return LayoutSpec(name, int(n_channels), speakers, _labels(speakers, n_channels), is_standard_omniphony)


def _sequential(name, names, standard=False):
    speakers = [make_speaker(n, 2 * i, 2 * i + 1) for i, n in enumerate(names)]
    return make_layout(name, 2 * len(names), speakers, standard)


def _hesuvi14_speakers():
    # Impulcifer 14트랙: 오른쪽 스피커는 (R 귀, L 귀) 순서로 저장된다
    table = (("FL", 0, 1), ("SL", 2, 3), ("BL", 4, 5), ("FC", 6, 13),
             ("FR", 8, 7), ("SR", 10, 9), ("BR", 12, 11))
    return [make_speaker(n, left, right) for n, left, right in table]


def _builtins():
    out = {
        "omniphony-32ch": _sequential("omniphony-32ch", STANDARD_ORDER, True),
        "omniphony-16ch": _sequential("omniphony-16ch", STANDARD_ORDER[:8], True),
        "hesuvi-14ch": make_layout("hesuvi-14ch", 14, _hesuvi14_speakers()),
    }
    extra = ("WL", "WR", "TFL", "TFR", "TSL", "TSR", "TBL", "TBR")
    out["hesuvi-30ch"] = make_layout(
        "hesuvi-30ch", 30,
        _hesuvi14_speakers() + [make_speaker(n, 14 + 2 * i, 15 + 2 * i) for i, n in enumerate(extra)])
    out["stereo-2ch"] = make_layout("stereo-2ch", 2, [make_speaker("FL", 0, 1, az=0, el=0, role="center")])
    out["stereo-4ch"] = _sequential("stereo-4ch", ("FL", "FR"))
    out["5.1-12ch"] = _sequential("5.1-12ch", ("FL", "FR", "FC", "LFE", "SL", "SR"))
    out["7.1-16ch"] = _sequential("7.1-16ch", STANDARD_ORDER[:8], True)
    out["7.1.4-24ch"] = _sequential("7.1.4-24ch", STANDARD_ORDER[:8] + ("TFL", "TFR", "TBL", "TBR"))
    out["9.1.4-28ch"] = _sequential("9.1.4-28ch", STANDARD_ORDER[:10] + ("TFL", "TFR", "TBL", "TBR"))
    return out


BUILTIN_LAYOUTS = _builtins()


def load_layout_json(path):
    """{"name", "n_channels", "speakers": [{"name", "left", "right", "az"?, "el"?, "role"?}]}"""
    with open(path, encoding="utf-8-sig") as fh:
        data = json.load(fh)
    try:
        speakers = [make_speaker(s["name"], s["left"], s["right"], s.get("az"), s.get("el"), s.get("role"))
                    for s in data["speakers"]]
        return make_layout(data.get("name", "custom"), data["n_channels"], speakers,
                           bool(data.get("standard_omniphony", False)))
    except (KeyError, TypeError) as exc:
        raise ValueError(f"레이아웃 JSON 형식이 잘못되었습니다({os.path.basename(str(path))}): {exc}") from exc


def parse_channels_sidecar(path, n_channels=None):
    """'FL-left FL-right ...' 형식(줄, 쉼표, 공백 구분)의 트랙 이름 목록."""
    with open(path, encoding="utf-8-sig") as fh:
        text = "\n".join(line.split("#", 1)[0] for line in fh)
    tokens = [t for t in re.split(r"[\s,;]+", text) if t]
    if n_channels is not None and len(tokens) != n_channels:
        raise ValueError(f"사이드카의 트랙 수({len(tokens)})와 입력 트랙 수({n_channels})가 다릅니다")
    ears, order = {}, []
    for i, token in enumerate(tokens):
        if token.upper() == "UNUSED":
            continue
        m = re.match(r"^(.+?)[-_](left|right|l|r)$", token, re.IGNORECASE)
        if not m:
            raise ValueError(f"사이드카 항목 형식이 잘못되었습니다: {token} (예: FL-left)")
        name = m.group(1).upper() if m.group(1).upper() in DEFAULT_DIRS else m.group(1)
        side = m.group(2)[0].lower()
        if name not in ears:
            ears[name] = {}
            order.append(name)
        if side in ears[name]:
            raise ValueError(f"사이드카에 {name}의 {side} 트랙이 두 번 있습니다")
        ears[name][side] = i
    speakers = []
    for name in order:
        if set(ears[name]) != {"l", "r"}:
            raise ValueError(f"사이드카의 {name}에 left/right 쌍이 모두 있어야 합니다")
        if name not in DEFAULT_DIRS:
            raise ValueError(f"표준 이름이 아닌 스피커 {name}은(는) --layout <json>으로 방향과 role을 지정하세요")
        speakers.append(make_speaker(name, ears[name]["l"], ears[name]["r"]))
    return make_layout("sidecar", len(tokens), speakers)


def write_channels_sidecar(path, layout):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(layout.channel_labels) + "\n")


def resolve_layout(n_channels, layout_arg="auto", sidecar_path=None):
    """명시 지정 > 사이드카 > 제한된 자동 인식."""
    if layout_arg != "auto":
        arg = str(layout_arg)
        if arg.lower().endswith(".json") or os.path.isfile(arg):
            layout = load_layout_json(arg)
        elif arg in BUILTIN_LAYOUTS:
            layout = BUILTIN_LAYOUTS[arg]
        else:
            raise ValueError(f"알 수 없는 레이아웃: {arg}. 사용 가능: {', '.join(BUILTIN_LAYOUTS)} 또는 JSON 경로")
        if n_channels is not None and layout.n_channels != n_channels:
            raise ValueError(f"레이아웃 {layout.name}은(는) {layout.n_channels}트랙인데 입력은 {n_channels}트랙입니다")
        return layout
    if sidecar_path and os.path.isfile(sidecar_path):
        return parse_channels_sidecar(sidecar_path, n_channels)
    if n_channels in AUTO_LAYOUTS:
        return BUILTIN_LAYOUTS[AUTO_LAYOUTS[n_channels]]
    raise ValueError(
        f"{n_channels}트랙은 배치가 모호해 자동 인식하지 않습니다(자동 인식: 14, 16, 30, 32). "
        "--layout <프리셋|json> 또는 <입력>.channels.txt를 지정하세요.")


def _direct_band(pair_seg, fs, lo, hi):
    sos = butter(4, [lo, hi], "bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, pair_seg, axis=0)


def _itd_us(y, fs):
    """양수면 왼쪽 귀가 늦다(오른쪽이 먼저)."""
    nfft = 1 << int(np.ceil(np.log2(2 * len(y))))
    r = np.fft.irfft(np.fft.rfft(y[:, 0], nfft) * np.conj(np.fft.rfft(y[:, 1], nfft)), nfft)
    lag = int(round(fs / 1000))
    v = np.r_[r[-lag:], r[:lag + 1]]
    i = int(np.clip(np.argmax(v), 1, len(v) - 2))
    a, b, c = v[i - 1], v[i], v[i + 1]
    frac = 0.5 * (a - c) / (a - 2 * b + c + 1e-30)
    return float((i - lag + frac) / fs * 1e6)


def check_track_swap(x, fs, layout, t0s):
    """|az| >= 20도 스피커의 직접음 ILD/ITD 부호를 확인한다. 위반 목록을 반환한다."""
    violations = []
    for sp in layout.speakers:
        if sp.role == "lfe" or sp.name not in t0s or abs(sp.az_deg) < 20 or abs(sp.az_deg) >= 180:
            continue
        end = min(t0s[sp.name] + int(round(0.005 * fs)), len(x))
        seg = np.stack([x[:end, sp.left_idx], x[:end, sp.right_idx]], 1).astype(np.float64)
        n = min(int(round(0.001 * fs)), end)
        seg[end - n:] *= (0.5 + 0.5 * np.cos(np.pi * np.arange(n) / n))[:, None]
        seg = np.vstack([seg, np.zeros((int(round(0.05 * fs)), 2))])
        e = np.sum(_direct_band(seg, fs, 500, 4000) ** 2, axis=0)
        i = 0 if sp.az_deg < 0 else 1
        ild = float(10 * np.log10(max(e[i], 1e-30) / max(e[1 - i], 1e-30)))
        itd = _itd_us(_direct_band(seg, fs, 500, 1500), fs)
        reasons = []
        if not ild > -0.5:
            reasons.append("ild")
        if (sp.az_deg < 0 and itd > 50) or (sp.az_deg > 0 and itd < -50):
            reasons.append("itd")
        if reasons:
            violations.append({"channel": sp.name, "ild_db": ild, "itd_us": itd, "reasons": reasons})
    return violations


def analyze_lfe(x, layout):
    """LFE 처리 방식: silent / scaled_fc_copy / passthrough."""
    sp = layout.lfe_speaker()
    if sp is None:
        return {"lfe_mode": "silent", "present": False}
    lfe = np.stack([x[:, sp.left_idx], x[:, sp.right_idx]], 1)
    if not np.any(lfe):
        return {"lfe_mode": "silent", "present": True}
    fc_sp = next((s for s in layout.speakers if s.name == "FC" and s.role != "lfe"), None)
    if fc_sp is not None:
        fc = np.stack([x[:, fc_sp.left_idx], x[:, fc_sp.right_idx]], 1)
        if np.any(fc):
            a = float(np.sum(lfe * fc) / max(np.sum(fc * fc), 1e-30))
            residual = float(np.sqrt(np.mean((lfe - a * fc) ** 2)) / max(np.sqrt(np.mean(lfe ** 2)), 1e-30))
            if residual <= 1e-3:
                return {"lfe_mode": "scaled_fc_copy", "present": True, "scale": a, "residual": residual}
    return {"lfe_mode": "passthrough", "present": True}
