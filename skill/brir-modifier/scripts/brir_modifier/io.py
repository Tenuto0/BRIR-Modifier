"""입력 로드, 잡음 바닥 측정, 48kHz/t0=1149/N=98646 또는 n_out 정규화와 역정규화, 출력 저장."""
from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

from . import layouts
from .dsp import FS as FS_CORE, N as N_CORE, bp_sos, db, ms, onset

T0_CORE = 1149


@dataclass
class LoadedInput:
    x: np.ndarray  # (N, C) float64
    fs: int
    layout: layouts.LayoutSpec
    name: str  # basename만 보관한다
    sha256: str
    file_format: str = "WAV"
    # explicit | sidecar | ichl | sidecar+ichl | filename | truehd_sibling | track_count | folder
    layout_source: str = "explicit"
    from_ichl: bool = False
    notes: tuple[str, ...] = ()


@dataclass
class NormMeta:
    fs_in: int
    n_in: int
    min_t0_in: int
    is_exact_canonical: bool
    head_shift: int = 0
    pre_pad: int = 0
    tail_cut_20_120_db: float | None = None
    head_trimmed_energy_db: float | None = None
    pre_pad_trimmed_energy_db: float | None = None
    kept_pre_ms: float = 0.0
    advisories: list = field(default_factory=list)


def speaker_t0(x, sp):
    return min(onset(x[:, sp.left_idx]), onset(x[:, sp.right_idx]))


def _sha256(paths):
    h = hashlib.sha256()
    for path in paths:
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()


def check_not_sweep(x, fs, name):
    """임펄스 응답이 아닌 녹음(스윕 등)을 거부한다."""
    duration = len(x) / fs
    if duration > 10.0:
        raise ValueError(f"{name}: 길이 {duration:.1f}s는 임펄스 응답이 아닙니다(10s 초과). 디컨볼루션한 IR을 넣으세요")
    if duration <= 2.0:
        return
    block = max(ms(100, fs), 1)
    n = len(x) // block
    e = np.array([np.mean(x[i * block:(i + 1) * block] ** 2) for i in range(n)])
    tail = float(np.mean(e[-max(n // 10, 1):]))
    if duration > 5.0 and db(tail / max(float(e.max()), 1e-30)) >= -15.0:
        raise ValueError(f"{name}: 끝부분 에너지가 커서 스윕 녹음 또는 IR이 아닌 신호로 보입니다")
    if tail > float(np.mean(e)):
        raise ValueError(f"{name}: 끝부분이 전체 평균보다 커서 임펄스 응답 형태가 아닙니다")


def _read(path, source=None):
    x, fs = sf.read(str(path) if source is None else source, dtype="float64", always_2d=True)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError(f"{Path(path).name}: 빈 파일이거나 NaN/Inf가 있습니다")
    return x, int(fs)


def _load_folder(folder, layout_arg):
    files = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".wav"),
                   key=lambda p: p.name.lower())
    if not files:
        raise ValueError(f"{folder.name}: WAV 파일이 없습니다")
    base = None
    sidecar = folder / "channels.txt"
    if layout_arg != "auto":
        base = layouts.resolve_layout(None, layout_arg)
    elif sidecar.is_file():
        base = layouts.parse_channels_sidecar(sidecar)
    known = {n.upper(): n for n in layouts.DEFAULT_DIRS}
    if base is not None:
        known.update({s.name.upper(): s.name for s in base.speakers})

    ears, fs0 = {}, None
    for path in files:
        m = re.match(r"^(.+?)(?:[-_ ](left|right|l|r))?$", path.stem, re.IGNORECASE)
        name = known.get(m.group(1).upper())
        if name is None:
            raise ValueError(f"{path.name}: 스피커 이름을 알 수 없습니다(--layout <json>으로 지정 가능)")
        x, fs = _read(path)
        if fs0 is None:
            fs0 = fs
        elif fs != fs0:
            raise ValueError(f"{path.name}: 샘플레이트가 다른 파일과 다릅니다")
        check_not_sweep(x, fs, path.name)
        slot = ears.setdefault(name, {})
        if m.group(2) is None:
            if x.shape[1] != 2:
                raise ValueError(f"{path.name}: 좌우 표시가 없는 파일은 스테레오여야 합니다")
            new = {"l": x[:, 0], "r": x[:, 1]}
        else:
            if x.shape[1] != 1:
                raise ValueError(f"{path.name}: 좌우 표시가 있는 파일은 모노여야 합니다")
            new = {m.group(2)[0].lower(): x[:, 0]}
        if set(new) & set(slot):
            raise ValueError(f"{path.name}: {name}의 트랙이 중복됩니다")
        slot.update(new)
    for name, slot in ears.items():
        if set(slot) != {"l", "r"}:
            raise ValueError(f"{name}: left/right 쌍이 모두 필요합니다")

    if base is None:
        order = sorted(ears, key=lambda n: (layouts.canonical_seed_id(n), n))
        base = layouts.make_layout("folder", 2 * len(order),
                                   [layouts.make_speaker(n, 2 * i, 2 * i + 1) for i, n in enumerate(order)])
    extra = set(ears) - {s.name for s in base.speakers}
    if extra:
        raise ValueError(f"레이아웃 {base.name}에 없는 스피커 파일이 있습니다: {sorted(extra)}")
    length = max(len(v) for slot in ears.values() for v in slot.values())
    out = np.zeros((length, base.n_channels))
    for sp in base.speakers:
        if sp.name in ears:
            for key, col in (("l", sp.left_idx), ("r", sp.right_idx)):
                v = ears[sp.name][key]
                out[:len(v), col] = v
    return LoadedInput(out, fs0, base, folder.name, _sha256(files),
                       layout_source="folder" if layout_arg == "auto" else "explicit")


def _resolve_partial_truehd(path, x, fs, order, m):
    """부분 TrueHD를 같은 폴더의 hrir.wav 또는 hesuvi.wav와 샘플 단위로 대조한다. 반환: (layout, 형제 파일명)."""
    siblings = {p.name.lower(): p for p in path.parent.iterdir() if p.is_file()}
    reasons = []
    for wanted in ("hrir.wav", "hesuvi.wav"):
        sibling = siblings.get(wanted)
        if sibling is None:
            continue
        try:
            y, sibling_fs = _read(sibling)
            spec = layouts.resolve_layout(y.shape[1], "auto", layouts.find_sidecar(sibling), sibling)
        except (ValueError, RuntimeError, OSError):
            reasons.append(f"{sibling.name}: 읽거나 배치를 해석할 수 없음")
            continue
        by_name = {s.name: s for s in spec.speakers if s.role != "lfe"}
        active = [sp for sp in (by_name.get(name) for name in order)
                  if sp is not None and np.any(y[:, sp.left_idx]) and np.any(y[:, sp.right_idx])]
        if sibling_fs == fs and len(active) == m and all(
                np.array_equal(x[:, 2 * i:2 * i + 2], sp.pair(y)) for i, sp in enumerate(active)):
            tracks = [f"{sp.name}-{ear}" for sp in active for ear in ("left", "right")]
            return layouts.layout_from_tracks(f"truehd-{m}ch", tracks), sibling.name
        reasons.append(f"{sibling.name}: 활성 채널 또는 샘플이 일치하지 않음")
    raise ValueError(
        f"{path.name}: 부분 TrueHD(스피커 {m}개)의 트랙 구성을 확인할 수 없습니다"
        f"({'; '.join(reasons) or '같은 폴더에 hrir.wav, hesuvi.wav 없음'}). "
        "--layout <json> 또는 <입력>.channels.txt를 지정하세요.")


def load_input(path, layout_arg="auto"):
    """다채널 WAV 1개 또는 스피커별 WAV 폴더를 읽는다."""
    path = Path(path)
    if path.is_dir():
        return _load_folder(path.resolve(), layout_arg)
    if not path.is_file():
        raise ValueError(f"입력이 없습니다: {path}")
    raw = path.read_bytes()  # 해시와 디코딩이 함께 쓴다
    info = sf.info(BytesIO(raw))
    x, fs = _read(path, BytesIO(raw))
    check_not_sweep(x, fs, path.name)
    if layout_arg != "auto":
        layout, source, notes = layouts.resolve_layout(x.shape[1], layout_arg), "explicit", ()
    else:
        layout, source, notes = layouts.resolve_layout_auto(x.shape[1], layouts.find_sidecar(path), path)
        if source == "truehd_sibling":
            _, order, m = layout
            layout, sibling = _resolve_partial_truehd(path, x, fs, order, m)
            notes = (f"{sibling}와 샘플이 일치해 부분 TrueHD의 트랙 구성을 결정했습니다.",)
    fmt = info.format if info.format in ("WAV", "WAVEX", "RF64") else "WAV"
    return LoadedInput(x, fs, layout, path.name, hashlib.sha256(raw).hexdigest(), fmt, source,
                       source in ("ichl", "sidecar+ichl"), notes)


def estimate_noise_floor(x_orig, fs_in, active_speakers, t0s_orig):
    """패딩과 리샘플 전 원본에서 500Hz~2kHz 잡음 바닥을 잰다.

    끝쪽 50ms 창과 그보다 125ms 앞선 50ms 창의 에너지를 비교한다. 차이가 1dB를 넘거나(감쇠 중인 잔향)
    t0+50ms 뒤에 두 창이 들어갈 길이(175ms)가 없으면 unknown이다.
    """
    sos = bp_sos(500, 2000, fs_in)
    channels = {}
    for sp in active_speakers:
        pair = sp.pair(x_orig)
        nonzero = np.nonzero(np.any(pair != 0, axis=1))[0]
        valid_end = int(nonzero[-1]) + 1
        t0 = t0s_orig[sp.name]
        start = t0 + ms(50, fs_in)
        w = ms(50, fs_in)
        gap = ms(125, fs_in)  # 두 창의 중심 간 거리
        entry = {"noise_floor_density_per_ms": None, "rel_direct_per_ms": None}
        channels[sp.name] = entry
        if valid_end - (gap + w) < start:
            continue
        margin = ms(50, fs_in)  # 잘라 거를 때 필터 과도 응답이 가라앉는 여유
        first = max(0, valid_end - gap - w - margin)
        f = sosfiltfilt(sos, pair[first:valid_end], axis=0)
        e1 = float(np.sum(f[-(gap + w):-gap] ** 2) / 2)
        e2 = float(np.sum(f[-w:] ** 2) / 2)
        if e1 <= 0 or e2 <= 0 or abs(10 * np.log10(e1 / e2)) > 1.0:
            continue
        density = (e1 + e2) / 2 / (w * 1000 / fs_in)
        head = sosfiltfilt(sos, pair[:min(valid_end, t0 + ms(5, fs_in) + margin)], axis=0)
        direct = float(np.sum(head[:t0 + ms(5, fs_in)] ** 2) / 2)
        entry["noise_floor_density_per_ms"] = density
        entry["rel_direct_per_ms"] = density / max(direct, 1e-30)
    known = sum(v["rel_direct_per_ms"] is not None for v in channels.values())
    status = "known" if channels and known == len(channels) else "partial" if known else "unknown"
    return {"status": status, "channels": channels}


def normalize_to_core(x_in, fs_in, layout, active_speakers, n_out=N_CORE):
    """(N_in, C)를 48kHz, min t0 = 1149, 길이 n_out(기본 98646)으로 만든다. 반환: (x_core, NormMeta).

    이미 표준 정규형(48kHz, min t0 = 1149, 길이 98646)인 입력은 n_out과 무관하게 그대로 반환하며,
    run_core가 spec.n_out까지 0으로 채운다.
    """
    target_n = int(n_out)
    if target_n < N_CORE:
        raise ValueError(f"n_out은 {N_CORE} 이상이어야 합니다: {target_n}")
    if not active_speakers:
        raise ValueError("신호가 있는 방향 채널이 없습니다")
    min_t0_in = min(speaker_t0(x_in, sp) for sp in active_speakers)
    if fs_in == FS_CORE and len(x_in) == N_CORE and min_t0_in == T0_CORE:
        return x_in, NormMeta(fs_in, len(x_in), min_t0_in, True)

    meta = NormMeta(fs_in, len(x_in), min_t0_in, False)
    if fs_in != FS_CORE:
        work = x_in
        if min_t0_in < ms(20, fs_in):
            meta.pre_pad = ms(30, fs_in)
            work = np.vstack([np.zeros((meta.pre_pad, x_in.shape[1])), x_in])
        g = math.gcd(FS_CORE, fs_in)
        up, down = FS_CORE // g, fs_in // g
        x48 = resample_poly(work, up, down, axis=0) * (down / up)  # 컨볼루션 이득 보존
    else:
        x48 = x_in.copy()

    cols = [i for sp in active_speakers for i in (sp.left_idx, sp.right_idx)]
    min_t0 = min(speaker_t0(x48, sp) for sp in active_speakers)
    meta.head_shift = T0_CORE - min_t0
    if meta.head_shift > 0:
        x48 = np.vstack([np.zeros((meta.head_shift, x48.shape[1])), x48])
    elif meta.head_shift < 0:
        cut = -meta.head_shift
        rel = db(np.sum(x48[:cut, cols] ** 2)
                 / max(np.sum(x48[min_t0:min_t0 + ms(5, FS_CORE), cols] ** 2), 1e-30))
        if rel > -80:
            meta.advisories.append(f"앞부분 절단 구간의 에너지가 직접음 대비 {rel:.1f} dB입니다")
        x48 = x48[cut:]

    if len(x48) > target_n:
        sos = butter(4, [20, 120], "bandpass", fs=FS_CORE, output="sos")
        low = sosfiltfilt(sos, x48, axis=0)
        total = float(np.sum(low ** 2))
        if total > 0:
            meta.tail_cut_20_120_db = db(np.sum(low[target_n:] ** 2) / total)
            if meta.tail_cut_20_120_db > -30:
                meta.advisories.append(
                    f"길이 절단으로 버린 20~120Hz 에너지가 {meta.tail_cut_20_120_db:.1f} dB입니다")
        x48 = x48[:target_n]
    elif len(x48) < target_n:
        x48 = np.vstack([x48, np.zeros((target_n - len(x48), x48.shape[1]))])
    return np.ascontiguousarray(x48), meta


def _trim_front(y, n, direct_end, fs):
    """앞 n샘플 제거. 제거분이 직접음 대비 -60dB를 넘으면 최대 5ms를 남긴다."""
    direct = float(np.sum(y[n:direct_end] ** 2))
    rel = db(np.sum(y[:n] ** 2) / max(direct, 1e-30))
    keep = min(ms(5, fs), n) if rel > -60 else 0
    return y[n - keep:], rel, keep


def denormalize_from_core(y_48, norm_meta, head_mode="trim"):
    """코어 출력을 입력의 시간축과 샘플레이트로 되돌린다."""
    if head_mode not in ("trim", "full"):
        raise ValueError(f"head_mode는 trim 또는 full이어야 합니다: {head_mode}")
    if norm_meta.is_exact_canonical:
        return y_48
    m = norm_meta
    fs_in = m.fs_in
    y = y_48
    kept_ms = 0.0
    if head_mode == "trim":
        if m.head_shift > 0:
            y, m.head_trimmed_energy_db, keep = _trim_front(y, m.head_shift, T0_CORE + ms(5, FS_CORE), FS_CORE)
            kept_ms += keep * 1000 / FS_CORE
        elif m.head_shift < 0:
            y = np.vstack([np.zeros((-m.head_shift, y.shape[1])), y])
    if fs_in != FS_CORE:
        g = math.gcd(FS_CORE, fs_in)
        up, down = FS_CORE // g, fs_in // g
        y = resample_poly(y, down, up, axis=0) * (up / down)
        if head_mode == "trim" and m.pre_pad:
            end = m.pre_pad + m.min_t0_in + ms(5, fs_in)
            y, m.pre_pad_trimmed_energy_db, keep = _trim_front(y, m.pre_pad, end, fs_in)
            kept_ms += keep * 1000 / fs_in
    m.kept_pre_ms = kept_ms
    return y


def save_output(path, y, fs, layout, file_format="WAV", *, embed_ichl=False):
    """float32 WAV를 쓰고(embed_ichl이면 ICHL 청크 포함), 비표준 레이아웃이면 <output>.channels.txt도 쓴다."""
    sf.write(str(path), y.astype(np.float32), fs, subtype="FLOAT", format=file_format)
    if embed_ichl:
        layouts.append_ichl_tracks(path, layout)
    if not layout.is_standard_layout:
        layouts.write_channels_sidecar(f"{os.fspath(path)}.channels.txt", layout)
