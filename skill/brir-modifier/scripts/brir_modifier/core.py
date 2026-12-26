"""9.1.4 BRIR 외부화·공간감 셰이핑 기준 코어(순수 메모리 연산, 파일 입출력 없음).

외부화와 공간감 극대화를 위한 핵심 DSP와 렌더링을 수행한다.
기본 ShapeConfig()에서는 난수 호출 순서, FFT 크기, 필터 계수, 부동소수점 연산 순서,
시드 선택이 기준 스크립트와 같아야 한다. 연산식을 정리하거나 순서를 바꾸지 말 것.
시간은 채널별 직접음 도착 t0 기준이다.
"""
from __future__ import annotations

import functools
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import next_fast_len
from scipy.ndimage import gaussian_filter1d, minimum_filter1d, uniform_filter1d
from scipy.optimize import brentq, minimize, root
from scipy.signal import butter, fftconvolve, istft, lfilter, sosfilt, sosfilt_zi, sosfiltfilt, stft
from scipy.signal.windows import tukey

from . import layouts

# 허용 범위 (ShapeConfig)
CONFIG_RANGES = {"early_db": (-12.0, -2.0), "late_db": (-15.0, -2.0), "low_rel_db": (-12.0, -2.0),
                 "plateau_ms": (80.0, 350.0), "decay_t": (0.35, 1.5),
                 "itdg_ms": (18.0, 25.0), "early_end_ms": (45.0, 65.0),
                 "air_start_hz": (2000.0, 12000.0), "air_max_db": (-3.0, 0.0),
                 "early_peak_rel_db": (-12.0, -6.0)}  # buildup_end_ms는 조건부 범위라 __post_init__에서 검사


def recommended_workers() -> int:
    """CLI와 GUI가 workers를 지정받지 않았을 때 쓰는 값. ShapeConfig의 기본값(1)과는 별개다."""
    return max(1, min(8, (os.cpu_count() or 1) // 2))


@dataclass(frozen=True)
class EarlyWindow:
    """초기반사 창(t0 기준 ms). a=itdg_ms, b=early_end_ms, build_end=buildup_end_ms(0이면 미사용)."""

    a: float
    b: float
    build_end: float

    @property
    def mask_end(self) -> float:
        return self.b + 10.0

    @property
    def full_end(self) -> float:
        return self.b + 11.5

    @property
    def trans_a(self) -> float:
        return self.b - 10.0

    @property
    def trans_b(self) -> float:
        return self.b + 8.0

    @property
    def fin_a(self) -> float:
        return self.b - 8.0

    @property
    def fin_b(self) -> float:
        return self.b + 8.0

    @property
    def late_eval_a(self) -> float:
        return self.b + 10.0

    @property
    def plat_65(self) -> float:
        return self.b + 15.0

    @property
    def level_a(self) -> float:
        return self.a + 3.0

    @property
    def level_b(self) -> float:
        return self.b + 5.0

    @property
    def xcorr_lo(self) -> float:
        return self.a - 8.0

    @property
    def xcorr_hi(self) -> float:
        return self.a - 2.0

    @property
    def transition_eval_a(self) -> float:
        return self.b - 10.0

    @property
    def transition_eval_b(self) -> float:
        return self.b + 15.0

    @property
    def effective_width_ms(self) -> float:
        return self.b - self.a - (0.5 * (self.build_end - self.a) if self.build_end > 0.0 else 0.0)


@dataclass(frozen=True)
class ShapeConfig:
    """셰이핑 설정. 기본값이 기준 결과를 재현한다."""

    early_db: float = -5.0
    late_db: float = -6.0
    low_rel_db: float = -12.0
    plateau_ms: float = 200.0
    decay_t: float = 0.72
    itdg_ms: float = 20.0
    base_seed: int = 20261220
    seed_pool: int = 12
    early_ap_seed_pool: int = 12
    early_control_count: int = 200
    workers: int = 1  # 2 이상이면 후기 시드 평가를 프로세스 병렬로 실행한다
    early_end_ms: float = 50.0
    buildup_end_ms: float = 0.0
    air_start_hz: float = 4000.0
    air_max_db: float = 0.0
    early_peak_rel_db: float = -8.5

    def __post_init__(self):
        for key, (lo, hi) in CONFIG_RANGES.items():
            if not lo <= getattr(self, key) <= hi:
                raise ValueError(f"{key}는 {lo} ~ {hi} 범위여야 합니다: {getattr(self, key)}")
        if not 25.0 <= self.early_end_ms - self.itdg_ms <= 40.0:
            raise ValueError(f"early_end_ms - itdg_ms는 25 ~ 40 ms여야 합니다: {self.early_end_ms - self.itdg_ms}")
        if not (self.buildup_end_ms == 0.0
                or self.itdg_ms + 10.0 <= self.buildup_end_ms <= self.early_end_ms - 10.0):
            raise ValueError(f"buildup_end_ms는 0 또는 {self.itdg_ms + 10.0} ~ {self.early_end_ms - 10.0} 범위여야 "
                             f"합니다: {self.buildup_end_ms}")
        if not self.plateau_ms >= self.early_end_ms + 20.0:
            raise ValueError(f"plateau_ms는 early_end_ms + 20 이상이어야 합니다: {self.plateau_ms}")
        for key in ("workers", "seed_pool", "early_ap_seed_pool", "early_control_count"):
            if getattr(self, key) < 1:
                raise ValueError(f"{key}는 1 이상이어야 합니다: {getattr(self, key)}")

    @property
    def window(self) -> EarlyWindow:
        return EarlyWindow(self.itdg_ms, self.early_end_ms, self.buildup_end_ms)

    @property
    def uses_legacy_early(self) -> bool:
        """초기반사 창과 공기 흡수가 기존 처리와 같은지."""
        return (self.itdg_ms == 20.0 and self.early_end_ms == 50.0 and self.buildup_end_ms == 0.0
                and self.air_max_db == 0.0)

    @property
    def is_default_profile(self) -> bool:
        # air_start_hz는 air_max_db가 0이면 쓰이지 않으므로 보지 않는다
        return (self.early_db == -5.0 and self.late_db == -6.0 and self.low_rel_db == -12.0
                and self.plateau_ms == 200.0 and self.decay_t == 0.72 and self.uses_legacy_early
                and self.early_peak_rel_db == -8.5)


@dataclass
class CoreResult:
    """run_core의 결과. rendered는 채널별 렌더 결과 dict다."""

    out_f64: np.ndarray
    out_f32: np.ndarray
    t0s: dict
    late_seeds: dict
    early_ap_seeds: dict
    early_flatten_steps: dict
    seed_info: dict
    seed_research: dict
    e1_seed_fix_log: list
    early_seed_selection: list
    mid_ild_log: list
    eq_info: dict
    target: list
    hrtf_weights: dict
    synthesis_info: dict
    dry: dict
    dry_raw: dict
    dry_low: dict
    low_gains: dict
    mid_gains: dict
    low_ild_info: dict
    lp_tail_info: dict
    mid_target: dict
    proj_info: dict
    trans: dict
    tg: dict
    rendered: dict
    config: object = None
    plan: object = None
    x_core: np.ndarray = None
    D: dict = None
    dref: dict = None
    early_modes: dict = None
    target_mode: str = "ground"
    low_repr_used: float = 1.7
    low_repr_mode: str = "default"
    low_repr_estimate: float = None
    lfe_info: dict = None
    order_clamped: list = None
    peak_limit: float = -13.5


# ---------------------------------------------------------------- 상수
FS, N = 48000, 98646
FADE_A, FADE_B = 91200, 96000
ORDER = ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR", "WL", "WR",
         "TFL", "TFR", "TSL", "TSR", "TBL", "TBR"]
SILENT = ["LFE", "TSL", "TSR"]
ACTIVE = [c for c in ORDER if c not in SILENT]
GROUND = ["FL", "FR", "FC", "BL", "BR", "SL", "SR", "WL", "WR"]
GROUND8 = [c for c in GROUND if c != "FC"]
CEIL = ["TFL", "TFR", "TBL", "TBR"]
DIRS = {"FL": (-30, 0), "FR": (30, 0), "FC": (0, 0), "WL": (-60, 0), "WR": (60, 0),
        "SL": (-90, 0), "SR": (90, 0), "BL": (-135, 0), "BR": (135, 0),
        "TFL": (-45, 45), "TFR": (45, 45), "TBL": (-135, 45), "TBR": (135, 45)}
PAIRS = [["FC"], ["FL", "FR"], ["WL", "WR"], ["SL", "SR"], ["BL", "BR"],
         ["TFL", "TFR"], ["TBL", "TBR"]]
LR_PAIRS = [p for p in PAIRS if len(p) == 2]

# 초기 반사
GATE_FADE_MS = 1.5
EARLY_FLATTENS = [0.30, 0.55, 0.75, 0.90, 1.00]
PHANTOM_E20_50_RANGE, PHANTOM_E20_50_MID = (-2.8, -2.4), -2.6
PEAK_20_50 = -13.5
T0_REF = 1150
E1_ITERS, E1_RIPPLE_GOAL, E1_MIN_GAIN = 6, 3.0, 0.03
E1_BAND, E1_MAX_DB = (200.0, 4000.0), 4.0
E1_RIPPLE_PASS = 3.1
E1_CONTROL_CHUNK = 8  # 자기상관 대조군 지연 평가 단위
AP_DELAYS = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]
AP_LEN = 512


# 직접음
ILD_ALPHA, ILD_MAX_DB = 0.5, 1.0
MID_ILD_MARGIN_DB, MID_CONTRA_MAX_DB, MID_ILD_RED_MAX_DB = 0.45, 2.0, 2.0
MID_CAP_SAFETY = 0.01  # FIR 맞춤 잔차가 상한을 넘지 않게 상한보다 약간 안쪽을 목표로 한다
# BL/BR을 먼저 확정해야 WL/WR 상한을 정할 수 있다
ILD_BANDS = {"2_4k": (2000, 4000), "4_8k": (4000, 8000)}
LP_T_LIMIT, LP_T_DONE, LP_20_100_LIMIT, LP_SLOPE_MAX = 0.75, 0.80, 0.28, 200.0

# EQ와 시드
EQ_EARLY_MAX, EQ_LATE_MAX, EARLY_CAP_DB = 4.0, 1.0, 2.0
EQ_ITERS = 3
PHANTOM_IC_GOAL = 0.13
RESEARCH_SEEDS = 3  # 재탐색 1회에서 채널당 시험하는 시드 수
LOW_REPR = 1.7      # 시드 평가용 g_lo / g_l

# 후기 투영
MARGIN, KPAD = 16384, 512
L_TOT = N + 2 * MARGIN
STFT_WINDOWS = (4096, 8192, 16384)
STFT_OUTER_ITERS = 4
BRENT_MAX = 2048

# 옥타브 대역
OCT_F = [125, 250, 500, 1000, 2000, 4000, 8000, 16000]
RATIO_F = [250, 500, 1000, 2000, 4000, 8000]

# 플래토/테이퍼 판정
PLAT_OCT_F = [250, 500, 1000, 2000, 4000, 8000, 16000]
SEG_CH_TOL = {250: 2.5, 500: 2.0, 1000: 1.5, 2000: 1.5, 4000: 1.5, 8000: 1.5, 16000: 1.5}
SEG_MEAN_TOL = {250: 0.8, 500: 0.6, 1000: 0.5, 2000: 0.5, 4000: 0.5, 8000: 0.5, 16000: 0.5}
TAPER_MEAN_TOL = {250: 1.5, 500: 1.0, 1000: 1.0, 2000: 1.0, 4000: 1.0, 8000: 1.0, 16000: 1.0}
LO_CENTERS = 157.5 + 15.0 * np.arange(23)


def ms(v):
    return int(round(v * FS / 1000))


def db(p):
    return float(10 * np.log10(max(float(p), 1e-30)))


def lin(d):
    return 10 ** (d / 10)


def pair(a, c):
    i = ORDER.index(c)
    return a[:, 2 * i:2 * i + 2]


def to32(a):
    """float32 파일에 저장했을 때의 값."""
    return a.astype(np.float32).astype(np.float64)


# ---------------------------------------------------------------- 필터
def _bp(lo, hi):
    return butter(4, [lo, hi], "bandpass", fs=FS, output="sos")


SOS = {
    "mid": _bp(500, 2000), "peak": _bp(500, 4000), "low": _bp(120, 250),
    "k4": _bp(4000 / np.sqrt(2), 4000 * np.sqrt(2)),
    "ic": _bp(250, 8000), "ild": _bp(150, 400), "hi": _bp(500, 8000),
    "xc": _bp(150, 700), "itd_mid": _bp(500, 1500),
}
OCT_SOS = {f: _bp(f / np.sqrt(2), min(f * np.sqrt(2), FS * 0.48)) for f in OCT_F}


_BP_ZI = {k: sosfilt_zi(v) for k, v in SOS.items()}
_OCT_ZI = {f: sosfilt_zi(v) for f, v in OCT_SOS.items()}


def _along(x, s, axis):
    index = [slice(None)] * x.ndim
    index[axis] = s
    return x[tuple(index)]


def _fast_sosfiltfilt(sos, x, zi=None, axis=0):
    """sosfiltfilt(sos, x, axis=axis)와 같은 연산. zi는 미리 계산한 sosfilt_zi(sos).

    반환 배열의 메모리 배치(시간축 연속 뷰)도 같아야 이후 np.sum의 합산 순서가 유지된다.
    """
    x = np.asarray(x)
    n_sections = len(sos)
    ntaps = 2 * n_sections + 1
    ntaps -= min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum())
    edge = int(ntaps * 3)
    if x.shape[axis] <= edge:  # 짧은 신호는 SciPy의 오류 처리를 그대로 쓴다
        return sosfiltfilt(sos, x, axis=axis)
    ext = np.concatenate((2 * _along(x, slice(0, 1), axis) - _along(x, slice(edge, 0, -1), axis),
                          x,
                          2 * _along(x, slice(-1, None), axis) - _along(x, slice(-2, -(edge + 2), -1), axis)),
                         axis=axis)
    zi = sosfilt_zi(sos) if zi is None else zi
    shape = [1] * x.ndim
    shape[axis] = 2
    zi = zi.reshape([n_sections] + shape)
    y = sosfilt(sos, ext, axis=axis, zi=zi * _along(ext, slice(0, 1), axis))[0]
    y_0 = _along(y, slice(-1, None), axis)
    y = sosfilt(sos, _along(y, slice(None, None, -1), axis), axis=axis, zi=zi * y_0)[0]
    return _along(_along(y, slice(None, None, -1), axis), slice(edge, -edge), axis)


def bp(x, key):
    return _fast_sosfiltfilt(SOS[key], x, _BP_ZI[key])


def energy(filtered, a, b):
    """양귀 에너지 평균."""
    return float(np.sum(filtered[a:b] ** 2) / filtered.shape[1])


def hp_causal(x, fc):
    sos = butter(2, fc, "high", fs=FS, output="sos")
    return sosfilt(np.vstack([sos, sos]), x, axis=0)  # LR4


def zp(x, gain_fn, nfft=1 << 18):
    """영위상 주파수 영역 필터. x: (N, 채널)."""
    f = np.fft.rfftfreq(nfft, 1 / FS)
    g = gain_fn(f)
    g = g[:, None] if g.ndim == 1 else g
    return np.fft.irfft(np.fft.rfft(x, nfft, axis=0) * g, nfft, axis=0)[:len(x)]


def ramp(f, a, b, log=False):
    """a 아래 0, b 위 1인 raised-cosine."""
    if log:
        u = np.log(np.maximum(f, 1e-9) / a) / np.log(b / a)
    else:
        u = (f - a) / (b - a)
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(u, 0, 1))


# shelf_hp의 영위상 셸프 마스크 (nf, 1)
SHELF_NFFT = 1 << 18
_SHELF_F = np.fft.rfftfreq(SHELF_NFFT, 1 / FS)
_SHELF_LOW = ((1.0 - ramp(_SHELF_F, 180.0, 280.0, log=True)) * ramp(_SHELF_F, 120.0, 150.0))[:, None]
_SHELF_MAIN = ramp(_SHELF_F, 180.0, 280.0, log=True)[:, None]


def rel_ms(t0):
    return (np.arange(N) - t0) * 1000 / FS


def gate_from(t0, win):
    """t0+win.a 전은 정확히 0인 합성 성분 게이트."""
    return ramp(rel_ms(t0), win.a, win.a + GATE_FADE_MS)[:, None]


def gate_cosine(t0, start_ms, stop_ms):
    """start_ms까지 1, stop_ms부터 0."""
    return (1.0 - ramp(rel_ms(t0), start_ms, stop_ms))[:, None]


def fin_of(t0, win):
    """후기 성분의 페이드인(기본 창에서 42~58ms)."""
    return np.sin(np.pi / 2.0 * np.clip((rel_ms(t0) - win.fin_a) / (win.fin_b - win.fin_a), 0.0, 1.0))[:, None]


def envelope_db_for(t, cfg):
    """t0 기준 초. plateau_ms까지 평탄(±20ms C2 전이), 이후 T=decay_t의 일정 지수 감쇠."""
    plateau = cfg.plateau_ms / 1000.0
    w = 0.040
    if not (cfg.plateau_ms == 200.0 and cfg.decay_t == 0.72):
        w = min(0.040, max(0.010, 2.0 * (plateau - cfg.window.b / 1000.0)))  # 전이 시작이 초기 끝보다 앞서지 않게
    u = np.clip((t - (plateau - 0.5 * w)) / w, 0.0, 1.0)
    hinge = w * (0.5 * u - np.sin(np.pi * u) / (2.0 * np.pi)) + np.maximum(t - (plateau + 0.5 * w), 0.0)
    return -(60.0 / cfg.decay_t) * hinge


def late_mask(t0, cfg):
    """후기 성분에 맨 마지막에 곱하는 진폭 포락선 * 페이드인 * 게이트."""
    win = cfg.window
    env = np.zeros(N)
    env[t0:] = 10.0 ** (np.maximum(envelope_db_for(np.arange(N - t0) / FS, cfg), -300.0) / 20.0)
    return env[:, None] * fin_of(t0, win) * gate_from(t0, win)


def out_fade():
    g = np.ones(N)
    n = FADE_B - FADE_A
    g[FADE_A:FADE_B] = 0.5 + 0.5 * np.cos(np.pi * np.arange(n) / n)
    g[FADE_B:] = 0
    return g[:, None]


FADE = out_fade()


# ---------------------------------------------------------------- 분석
def onset(ir):
    """1차원 배열 전용."""
    assert ir.ndim == 1
    p = np.abs(ir)
    return int(np.argmax(p >= p.max() * 0.1))


def centers(k0, k1):
    return 1000 * 2 ** (np.arange(k0, k1 + 1) / 3)


AN_C = centers(-7, 12)     # 약 200Hz~16kHz
EQ_C = centers(-12, 11)    # 약 63Hz~12.5kHz
PROJ_C = centers(-9, 12)   # 125Hz~16kHz, 22개
EQ_MID = (EQ_C > 490) & (EQ_C < 2050)
NFFT_AN = 1 << 17
IC_HI = (AN_C >= 490) & (AN_C <= 8100)
IC_LO = (AN_C >= 245) & (AN_C < 490)
PROJ_IC_SEL = (PROJ_C >= 245) & (PROJ_C <= 8100)


def band_stats(seg, cs=AN_C, nfft=NFFT_AN):
    """(n, 2) 구간의 1/3옥타브 PL, PR, 교차(실수부)."""
    return _band_stats_spec(np.fft.rfft(seg, nfft, axis=0), cs, nfft)


def _band_stats_spec(S, cs, nfft):
    """band_stats의 본체. S = rfft(seg, nfft, axis=0)."""
    f = np.fft.rfftfreq(nfft, 1 / FS)
    pl, pr, x = (np.zeros(len(cs)) for _ in range(3))
    for i, c in enumerate(cs):
        m = (f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))
        pl[i] = np.sum(np.abs(S[m, 0]) ** 2)
        pr[i] = np.sum(np.abs(S[m, 1]) ** 2)
        x[i] = np.sum((S[m, 0] * np.conj(S[m, 1])).real)
    return pl, pr, x


def spectrum(seg):
    pl, pr, _ = band_stats(seg, EQ_C)
    return (pl + pr) / 2 + 1e-30


def mid_rel(p):
    """500Hz~2kHz dB 평균을 0으로 한 스펙트럼(dB)."""
    d = 10 * np.log10(p)
    return d - d[EQ_MID].mean()


def segment(y, a, b, fade=ms(5)):
    s = y[a:b].copy()
    w = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
    s[:fade] *= w[:, None]
    s[-fade:] *= w[::-1][:, None]
    return s


def ic_of(stats):
    pl, pr, x = stats
    return x / np.sqrt(pl * pr + 1e-30)


def broad_ic(seg):
    return float(np.sum(seg[:, 0] * seg[:, 1]) / np.sqrt(np.sum(seg[:, 0] ** 2) * np.sum(seg[:, 1] ** 2) + 1e-30))


def late_ic(sig, t0):
    """100~900ms IC, 4kHz 이상은 100~600ms."""
    long = ic_of(band_stats(segment(sig, t0 + ms(100), t0 + ms(900))))
    short = ic_of(band_stats(segment(sig, t0 + ms(100), t0 + ms(600))))
    return np.where(AN_C >= 3999, short, long)


def fine_grid(lo, hi):
    k0 = int(np.ceil(24 * np.log2(lo / 1000) - 1e-9))
    k1 = int(np.floor(24 * np.log2(hi / 1000) + 1e-9))
    return 1000 * 2 ** (np.arange(k0, k1 + 1) / 24)


def fine_db(x, fc, nfft):
    """(n, ch) 신호의 1/24옥타브 대역 평균 전력(dB). 반환 (대역, ch)."""
    return _fine_db_power(np.abs(np.fft.rfft(x, nfft, axis=0)) ** 2, fc, nfft)


def _fine_db_power(P, fc, nfft):
    """fine_db의 본체. P = |rfft(x, nfft, axis=0)|^2."""
    df = FS / nfft
    lo = np.ceil(fc * 2 ** (-1 / 48) / df).astype(int)
    hi = np.maximum(np.ceil(fc * 2 ** (1 / 48) / df).astype(int), lo + 1)
    cs = np.vstack([np.zeros((1, P.shape[1])), np.cumsum(P, axis=0)])
    return 10 * np.log10(np.maximum((cs[hi] - cs[lo]) / (hi - lo)[:, None], 0) + 1e-30)


def smooth9(d):
    """(대역, ch)의 9점 이동평균(edge 패딩)."""
    p = np.pad(d, ((4, 4), (0, 0)), mode="edge")
    return np.mean([p[i:i + len(d)] for i in range(9)], axis=0)


def ripple_std(x, lo, hi, nfft=NFFT_AN):
    """1/24옥타브 리플 표준편차(dB), 양귀 평균."""
    return _ripple_of(fine_db(x, fine_grid(lo, hi), nfft))


def _ripple_of(d):
    return float(np.mean(np.std(d - smooth9(d), axis=0)))


def edc_time(e, a_ms=180, b_ms=500):
    """t0부터의 에너지 열에서 a~b ms 회귀 감쇠 시간."""
    c = np.cumsum(e[::-1])[::-1]
    edc = 10 * np.log10(c / (c[0] + 1e-30) + 1e-30)
    idx = np.arange(ms(a_ms), ms(b_ms))
    slope = np.polyfit(idx / FS, edc[idx], 1)[0]
    return float(-60 / slope) if slope < 0 else float("nan")


def octave_energy(y, t0, f):
    return np.sum(_fast_sosfiltfilt(OCT_SOS[f], y, _OCT_ZI[f])[t0:] ** 2, axis=1)


def decay_by_band(y, t0, bands=OCT_F, a_ms=180, b_ms=500):
    return {f: edc_time(octave_energy(y, t0, f), a_ms, b_ms) for f in bands}


def peak_20_50(y, t0, dref, win):
    e = uniform_filter1d(bp(y, "peak") ** 2, ms(1), axis=0, mode="constant") * ms(1) / dref
    return db(e[t0 + ms(win.a):t0 + ms(win.b)].max())


def density20(y):
    return uniform_filter1d(np.mean(bp(y, "mid") ** 2, axis=1), ms(20), mode="constant")


def smooth_dev(e, t0, theory, win):
    """late_eval_a(기본 60)~400ms 20ms 평활 밀도와 같은 평활의 이론 곡선 차(dB, 평균 레벨 맞춤)."""
    got = e[t0 + ms(win.late_eval_a):t0 + ms(400)]
    th = uniform_filter1d(theory, ms(20), mode="constant")[ms(win.late_eval_a):ms(400)]
    d = 10 * np.log10(got + 1e-30) - 10 * np.log10(th + 1e-30) - db(np.mean(got) / np.mean(th))
    return float(np.max(np.abs(d)))


def tukey_win(n, alpha=0.25):
    return tukey(n, alpha)


def smooth5(d):
    """(대역, ch)의 5점 이동평균(edge 패딩)."""
    p = np.pad(d, ((2, 2), (0, 0)), mode="edge")
    return np.mean([p[i:i + len(d)] for i in range(5)], axis=0)


def fixed_band_db(x, centers_hz=LO_CENTERS, half_bw=7.5, nfft=1 << 16):
    """(n, ch) 신호의 고정 폭 대역 평균 전력(dB). 반환 (대역, ch)."""
    P = np.abs(np.fft.rfft(x, nfft, axis=0)) ** 2
    df = FS / nfft
    lo = np.ceil((centers_hz - half_bw) / df).astype(int)
    hi = np.maximum(np.ceil((centers_hz + half_bw) / df).astype(int), lo + 1)
    cs = np.vstack([np.zeros((1, P.shape[1])), np.cumsum(P, axis=0)])
    return 10 * np.log10(np.maximum((cs[hi] - cs[lo]) / (hi - lo)[:, None], 0) + 1e-30)


def ripple_lo_ears(seg_win, nfft=1 << 16):
    d = fixed_band_db(seg_win, nfft=nfft)
    return np.std(d - smooth5(d), axis=0)


def ripple_hi_ears(seg_win, nfft=1 << 16):
    d = fine_db(seg_win, fine_grid(500, 8000), nfft)
    return np.std(d - smooth9(d), axis=0)


PLAT_WIN_B = ms(400)


@functools.lru_cache(maxsize=None)
def _plat_window(win):
    """(플래토 평가 시작 샘플, Tukey 창)."""
    start = ms(win.late_eval_a)
    return start, tukey_win(PLAT_WIN_B - start, 0.25)


def plateau_eval(sig, t0, theory, win):
    """시드 점수, 재탐색, 검증이 함께 쓰는 평가. sig: (N, 2), theory: t0부터의 밀도 이론 곡선."""
    start, taper = _plat_window(win)
    early = ms(win.plat_65)
    seg = sig[t0 + start:t0 + PLAT_WIN_B] * taper[:, None]
    r_hi, r_lo = ripple_hi_ears(seg), ripple_lo_ears(seg)

    seg_lin, taper_lin, seg_dev, taper_dev = {}, {}, {}, {}
    th_seg_lin, th_taper_lin, th_seg_db, th_taper_db = {}, {}, {}, {}
    for f in PLAT_OCT_F:
        e = octave_energy(sig, t0, f)
        e_65_200 = float(np.sum(e[early:ms(200)]))
        e_200_350 = float(np.sum(e[ms(200):ms(350)]))
        e_65_350 = e_65_200 + e_200_350
        e_350_550 = float(np.sum(e[ms(350):ms(550)]))
        s_lin = e_200_350 / max(e_65_200, 1e-30)
        t_lin = e_350_550 / max(e_65_350, 1e-30)
        th_s_lin = float(np.sum(theory[ms(200):ms(350)]) / max(np.sum(theory[early:ms(200)]), 1e-30))
        th_t_lin = float(np.sum(theory[ms(350):ms(550)]) / max(np.sum(theory[early:ms(350)]), 1e-30))
        seg_lin[f], taper_lin[f] = s_lin, t_lin
        th_seg_lin[f], th_taper_lin[f] = th_s_lin, th_t_lin
        th_seg_db[f], th_taper_db[f] = db(th_s_lin), db(th_t_lin)
        seg_dev[f] = db(s_lin) - db(th_s_lin)
        taper_dev[f] = db(t_lin) - db(th_t_lin)

    mid_power = np.mean(bp(sig, "mid") ** 2, axis=1)
    m_t = mid_power[t0:]
    rel_500_lin = float(np.mean(m_t[ms(495):ms(505)]) / max(np.mean(m_t[early:ms(350)]), 1e-30))
    th_500_lin = float(np.mean(theory[ms(495):ms(505)]) / max(np.mean(theory[early:ms(350)]), 1e-30))
    return {
        "ripple_hi_ears": r_hi, "ripple_hi_mean": float(np.mean(r_hi)), "ripple_hi_max": float(np.max(r_hi)),
        "ripple_lo_ears": r_lo, "ripple_lo_mean": float(np.mean(r_lo)), "ripple_lo_max": float(np.max(r_lo)),
        "seg_ratio_lin": seg_lin, "taper_ratio_lin": taper_lin,
        "seg_dev_db": seg_dev, "taper_dev_db": taper_dev,
        "th_seg_lin": th_seg_lin, "th_taper_lin": th_taper_lin,
        "th_seg_db": th_seg_db, "th_taper_db": th_taper_db,
        "smooth_60_400_db": smooth_dev(uniform_filter1d(mid_power, ms(20), mode="constant"), t0, theory, win),
        "rel_500_lin": rel_500_lin, "th_500_lin": th_500_lin,
        "rel_500_dev_db": db(rel_500_lin) - db(th_500_lin),
    }


def metrics(y, t0, win):
    """고정 창 지표와 모델 창(win) 지표(e_early, e_late, direct_over_e_early, 저역 비)."""
    m = bp(y, "mid")
    k = bp(y, "k4")
    lo = bp(y, "low")
    d = energy(m, 0, t0 + ms(5))
    seg = lambda a, b: energy(m, a, b)
    low_ratio = db(energy(lo, t0 + ms(win.b), N) / energy(lo, 0, t0 + ms(15)))
    mid_ratio = db(seg(t0 + ms(50), N) / d)
    late_ratio = db(seg(t0 + ms(win.b), N) / d)
    return {
        "e_early_db": db(seg(t0 + ms(win.a), t0 + ms(win.b)) / d),
        "e_late_db": late_ratio,
        "direct_over_e_early_db": db(d / seg(t0 + ms(5), t0 + ms(win.b))),
        "e_late_160_db": db(seg(t0 + ms(win.b), t0 + ms(160)) / d),
        "drr_db": db(d / seg(t0 + ms(5), N)),
        "direct_over_5_50_db": db(d / seg(t0 + ms(5), t0 + ms(50))),
        "c50_db": db(seg(0, t0 + ms(50)) / seg(t0 + ms(50), N)),
        "c80_db": db(seg(0, t0 + ms(80)) / seg(t0 + ms(80), N)),
        "c80_4k_db": db(energy(k, 0, t0 + ms(80)) / energy(k, t0 + ms(80), N)),
        "e20_50_db": db(seg(t0 + ms(20), t0 + ms(50)) / d),
        "e50_plus_db": mid_ratio,
        "e50_160_db": db(seg(t0 + ms(50), t0 + ms(160)) / d),
        "e160_db": db(seg(t0 + ms(160), N) / d),
        "e80_plus_db": db(seg(t0 + ms(80), N) / d),
        "e80_250_db": db(seg(t0 + ms(80), t0 + ms(250)) / d),
        "e250_320_db": db(seg(t0 + ms(250), t0 + ms(320)) / d),
        "e300_plus_db": db(seg(t0 + ms(300), N) / d),
        "e250_500_db": db(seg(t0 + ms(250), t0 + ms(500)) / d),
        "e500_plus_db": db(seg(t0 + ms(500), N) / d),
        "low_late_ratio_db": low_ratio,
        "low_minus_mid_ratio_db": low_ratio - late_ratio,
    }


def octave_ratios(y, t0, win):
    out = {}
    for f in RATIO_F:
        s = _fast_sosfiltfilt(OCT_SOS[f], y, _OCT_ZI[f])
        out[f] = db(energy(s, t0 + ms(win.b), N) / energy(s, 0, t0 + ms(5)))
    return out


def energy_20_100(y):
    nfft = 1 << 18
    f = np.fft.rfftfreq(nfft, 1 / FS)
    S = np.fft.rfft(y, nfft, axis=0)[(f >= 20) & (f <= 100)]
    return float(np.sum(np.abs(S) ** 2))


def ipsi_ild(y, az):
    """대역별 총합 ILD(dB): 음원 쪽 귀 / 반대편 귀."""
    nfft = 1 << 17
    f = np.fft.rfftfreq(nfft, 1 / FS)
    P = np.abs(np.fft.rfft(y, nfft, axis=0)) ** 2
    i = ipsi_index(az)
    out = {}
    for k, (a, b) in ILD_BANDS.items():
        m = (f >= a) & (f < b)
        out[k] = db(P[m, i].sum() / P[m, 1 - i].sum())
    return out


# ---------------------------------------------------------------- 직접음 분해, 저역 ILD 보정, 재분할, 꼬리 감쇠
def split_direct(x, t0):
    lp = zp(x, lambda f: 1 - ramp(f, 120, 250))
    hi = zp(x, lambda f: ramp(f, 400, 700))
    mid = x - lp - hi

    def gate(end_ms, stop_ms):
        g = np.zeros(N)
        a, b = t0 + ms(end_ms), t0 + ms(stop_ms)
        g[:a] = 1
        g[a:b] = 0.5 + 0.5 * np.cos(np.pi * np.arange(b - a) / (b - a))
        return g[:, None]

    dry = lp + mid * gate(12, 15) + hi * gate(5, 7)
    return dry, x - lp


def direct_window(sig, t0):
    g = np.zeros(N)
    a, b = t0 + ms(10), t0 + ms(12)
    g[:a] = 1
    g[a:b] = 0.5 + 0.5 * np.cos(np.pi * np.arange(b - a) / (b - a))
    return sig * g[:, None]


def band_power(seg, lo=150, hi=400):
    nfft = 1 << 17
    f = np.fft.rfftfreq(nfft, 1 / FS)
    S = np.fft.rfft(seg, nfft, axis=0)[(f >= lo) & (f <= hi)]
    return np.sum(np.abs(S) ** 2, axis=0)


ILD_M = ms(20)


def ild_fir_combined(low_gains_db, mid_gains_db):
    """저역+중역 보정을 합친 귀별 영위상 FIR (2M+1, 2). 보정분(h - delta)에만 ±20ms Hann 창."""
    nfft = 1 << 16
    f = np.fft.rfftfreq(nfft, 1 / FS)
    shape_lo = ramp(f, 120.0, 150.0) * (1.0 - ramp(f, 400.0, 500.0))
    shape_mid = ramp(f, 450.0, 600.0) * (1.0 - ramp(f, 2000.0, 2800.0))
    win = np.hanning(2 * ILD_M + 3)[1:-1]
    out = []
    for i in range(2):
        h = np.fft.irfft(10.0 ** ((low_gains_db[i] * shape_lo + mid_gains_db[i] * shape_mid) / 20.0), nfft)
        s = np.r_[h[-ILD_M:], h[:ILD_M + 1]]
        s[ILD_M] -= 1
        s *= win
        s[ILD_M] += 1
        out.append(s)
    return np.stack(out, 1)


def apply_fir_zero_phase(x, fir):
    return np.stack([fftconvolve(x[:, i], fir[:, i])[ILD_M:ILD_M + N] for i in range(2)], 1)


def ild_fir(gains_db):
    """저역 보정만 있는 FIR."""
    return ild_fir_combined(gains_db, np.zeros(2))


def itd_us(seg, key="ild"):
    y = bp(seg, key)
    nfft = 1 << 18
    r = np.fft.irfft(np.fft.rfft(y[:, 0], nfft) * np.conj(np.fft.rfft(y[:, 1], nfft)), nfft)
    lag = 48
    v = np.r_[r[-lag:], r[:lag + 1]]
    i = int(np.clip(np.argmax(v), 1, len(v) - 2))
    a, b, c = v[i - 1], v[i], v[i + 1]
    frac = 0.5 * (a - c) / (a - 2 * b + c + 1e-30)
    return float((i - lag + frac) / FS * 1e6)


def correct_low_ild(dry, t0, az, is_center):
    """150~400Hz 직접음 ILD를 양귀 합 에너지를 유지한 채 줄인다. 반환: (dry_corr, 기록, 귀별 이득)."""
    p = band_power(direct_window(dry, t0))
    ild = db(p[0] / p[1])
    eligible = not is_center and abs(az) < 180 and ((az < 0 and ild > 0) or (az > 0 and ild < 0))
    gains, out, alpha_used = np.zeros(2), dry, 1.0
    fir = ild_fir(gains)
    if eligible:
        for alpha in np.arange(ILD_ALPHA, 0.999, 0.02):
            r = lin(alpha * ild - ild)
            gr2 = (p[0] + p[1]) / (r * p[0] + p[1])
            want = np.array([r * gr2 * p[0], gr2 * p[1]])
            g = np.array([db(r * gr2), db(gr2)])
            for _ in range(10):
                f_try = ild_fir(g)
                y = apply_fir_zero_phase(dry, f_try)
                err = 10 * np.log10(want / band_power(direct_window(y, t0)))
                if np.abs(err).max() < 0.01 or np.abs(g).max() > 2 * ILD_MAX_DB:
                    break
                g = g + err
            if np.abs(g).max() <= ILD_MAX_DB and np.abs(err).max() < 0.05:
                gains, out, alpha_used, fir = g, y, float(alpha), f_try
                break

    q = band_power(direct_window(out, t0))
    nfft = 1 << 18
    f = np.fft.rfftfreq(nfft, 1 / FS)
    H = 20 * np.log10(np.abs(np.fft.rfft(fir, nfft, axis=0)) + 1e-30)
    before, after = itd_us(direct_window(dry, t0)), itd_us(direct_window(out, t0))
    info = {
        "applied": bool(alpha_used < 1.0), "eligible": bool(eligible),
        "ild_before_db": ild, "ild_after_db": db(q[0] / q[1]), "alpha": alpha_used,
        "gain_l_db": float(gains[0]), "gain_r_db": float(gains[1]),
        "response_max_db_below_100": float(np.abs(H[f <= 100]).max()),
        "response_max_db_above_550": float(np.abs(H[f >= 550]).max()),
        "sum_energy_change_db": db(q.sum() / p.sum()),
        "itd_before_us": before, "itd_after_us": after, "itd_change_us": abs(after - before),
    }
    return out, info, np.array(gains, dtype=float)


def ear_mid(sig, a=0, b=N):
    """500Hz~2kHz 귀별 에너지."""
    return np.sum(bp(sig, "mid")[a:b] ** 2, axis=0)


def ipsi_index(az):
    return 0 if az < 0 else 1


def side_ild(e, az):
    """귀별 에너지 (L, R) -> 음원 쪽 / 반대편 (dB)."""
    i = ipsi_index(az)
    return db(e[i] / max(e[1 - i], 1e-30))


def resplit_120(dry_ild, t0):
    """120~150Hz 경계에서 다시 나눠 위쪽은 t0+15~45ms에 0으로 줄인다."""
    lo120 = zp(dry_ild, lambda f: 1.0 - ramp(f, 120.0, 150.0))
    up120 = dry_ild - lo120
    dry_re = lo120 + up120 * gate_cosine(t0, 15.0, 45.0)
    dry_re[:t0 + ms(15)] = dry_ild[:t0 + ms(15)]
    return dry_re


def damp_lp_tail(c, dry_re, dry_ild, orig_pair, t0):
    """t0+120ms 뒤의 lo120 성분만 감쇠한다. 반환: (dry_damped, 기록)."""
    lp_part = zp(dry_re, lambda f: 1.0 - ramp(f, 120.0, 150.0))
    rest_part = dry_re - lp_part
    t_rel_s = (np.arange(N) - t0) / FS
    cum_t = np.cumsum(ramp(t_rel_s, 0.120, 0.140)) / FS
    keep = t_rel_s <= 0.120
    e_orig, e_ild = energy_20_100(orig_pair), energy_20_100(dry_ild)

    def apply(slope):
        if slope <= 0:
            return dry_re.copy()
        out = rest_part + lp_part * (10.0 ** (-slope * cum_t / 20.0))[:, None]
        out[keep] = dry_re[keep]
        return out

    def deltas(y):
        e = energy_20_100(y)
        return db(e / e_orig), db(e / e_ild)

    def within(y):
        return max(abs(v) for v in deltas(y)) <= LP_20_100_LIMIT

    def t125(y):
        return edc_time(octave_energy(y, t0, 125))

    t_orig = t125(dry_re)
    slope, iterations, limited = 0.0, 0, False
    out, t_now = dry_re.copy(), t_orig
    if not (np.isfinite(t_orig) and t_orig <= LP_T_LIMIT):
        slope = 60.0 / LP_T_LIMIT - (60.0 / t_orig if np.isfinite(t_orig) else 0.0)
        while True:
            out = apply(slope)
            if not within(out):
                lo, hi = 0.0, slope
                for _ in range(30):
                    half = (lo + hi) / 2
                    lo, hi = (half, hi) if within(apply(half)) else (lo, half)
                slope, out, limited = lo, apply(lo), True
                t_now = t125(out)
                break
            t_now = t125(out)
            if (np.isfinite(t_now) and t_now <= LP_T_DONE) or iterations >= 3 or slope >= LP_SLOPE_MAX:
                break
            if np.isfinite(t_now):
                slope += max(max(60.0 / LP_T_LIMIT - 60.0 / t_now, 0.0), 10.0)
            else:
                slope += 20.0
            slope = min(slope, LP_SLOPE_MAX)
            iterations += 1
    d_orig, d_ild = deltas(out)
    info = {
        "channel": c, "applied": bool(slope > 0), "before_T125_s": t_orig, "after_T125_s": t_now,
        "slope_db_per_s": float(slope), "iterations": iterations, "limited_by_20_100": limited,
        "dry_20_100_delta_vs_orig_db": d_orig, "dry_20_100_delta_vs_ild_db": d_ild,
        "dry_T_before_by_band_s": decay_by_band(dry_re, t0),
        "dry_T_after_by_band_s": decay_by_band(out, t0),
    }
    return out, info


# ---------------------------------------------------------------- HRTF 기저
def kernel_of(xhp, t0):
    k = xhp[t0 - ms(1):t0 + ms(6)].copy()
    n = ms(1)
    k[-n:] *= (0.5 + 0.5 * np.cos(np.pi * np.arange(n) / n))[:, None]
    k[:8] *= (0.5 - 0.5 * np.cos(np.pi * np.arange(8) / 8))[:, None]
    return k / np.sqrt(np.sum(k ** 2) / 2)


def area_weights(plan):
    n = 20000
    z = 1 - 2 * (np.arange(n) + 0.5) / n
    ph = np.arange(n) * np.pi * (3 - np.sqrt(5))
    pts = np.stack([np.sqrt(1 - z ** 2) * np.cos(ph), np.sqrt(1 - z ** 2) * np.sin(ph), z], 1)
    az = np.radians([plan.az[c] for c in plan.active])
    el = np.radians([plan.el[c] for c in plan.active])
    v = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)
    cnt = np.bincount(np.argmax(pts @ v.T, 1), minlength=len(plan.active)) / n
    return np.array([np.mean([cnt[plan.active.index(c)] for c in p]) for p in plan.fit_groups])


def fit_weights(kernels, target, plan):
    active = plan.active
    if len(active) <= 2:
        w = np.full(len(active), 1.0 / len(active))
        share = float(sum(w[i] for i, c in enumerate(active) if plan.role[c] == "ceiling"))
        return w, {"weights": dict(zip(active, w.tolist())), "ceiling_share": share, "optimizer": "uniform"}
    stats = [band_stats(kernels[c], nfft=8192) for c in active]
    P = [np.array([s[i] for s in stats]).T for i in range(3)]  # (대역, 방향)
    M = np.array([[1.0 if c in p else 0.0 for p in plan.fit_groups] for c in active])
    size = M.sum(0)
    ceil = np.array([len(p) if plan.role[p[0]] == "ceiling" else 0 for p in plan.fit_groups], float)
    v0 = area_weights(plan)
    v0 = v0 / (v0 @ size)
    sel = AN_C <= 8500
    tl, tr, _ = target
    tic = ic_of(target)[sel]
    tsl, tsr = 10 * np.log10(tl[sel]), 10 * np.log10(tr[sel])

    def cost(v):
        w = M @ v
        pl, pr, x = P[0] @ w, P[1] @ w, P[2] @ w
        ic = x[sel] / np.sqrt(pl[sel] * pr[sel] + 1e-30)
        dl = 10 * np.log10(pl[sel] + 1e-30) - tsl
        dr = 10 * np.log10(pr[sel] + 1e-30) - tsr
        off = np.mean(np.r_[dl, dr])
        return (np.mean((ic - tic) ** 2) / 0.1 ** 2 + np.mean(np.r_[dl - off, dr - off] ** 2) / 4 ** 2
                + 20 * np.sum((v - v0) ** 2))

    constraints = [{"type": "eq", "fun": lambda v: v @ size - 1}]
    if 0 < ceil.sum() < len(active):  # 지상과 천장이 모두 있을 때만 천장 비중 25~35%
        constraints += [{"type": "ineq", "fun": lambda v: v @ ceil - 0.25},
                        {"type": "ineq", "fun": lambda v: 0.35 - v @ ceil}]
    res = minimize(cost, v0, method="SLSQP", bounds=[(0, 1)] * len(plan.fit_groups), constraints=constraints,
                   options={"maxiter": 500})
    w = np.maximum(M @ res.x, 0)
    return w, {"weights": dict(zip(active, w.tolist())), "ceiling_share": float(res.x @ ceil),
               "optimizer": res.message}


# ---------------------------------------------------------------- 후기 잔향: 원시 잡음과 크기, 위상차 동시 투영
def solve_gamma(u, ic):
    """mean(cos(pi * u**gamma)) == ic가 되는 gamma. u = |위상차| / pi."""
    lu = np.log(np.maximum(u, 1e-12))

    def fn(g):
        return float(np.mean(np.cos(np.pi * np.exp(g * lu)))) - ic

    f_lo = fn(0.05)
    if f_lo >= 0:
        return 0.05
    f_hi = fn(20.0)
    if f_hi <= 0:
        return 20.0
    ends = {0.05: f_lo, 20.0: f_hi}  # brentq가 다시 묻는 양 끝점
    return float(brentq(lambda g: ends[g] if g in ends else fn(g), 0.05, 20.0, xtol=2e-3, maxiter=25, disp=False))


class Projector:
    """1/3옥타브 크기 목표와 IC 목표. 창 길이별 표는 한 번만 만든다."""

    def __init__(self, target):
        bw = AN_C * (2 ** (1 / 6) - 2 ** (-1 / 6))
        sc = np.sqrt(np.mean(target[0] / bw + target[1] / bw) / 2)
        self.mag_l = np.sqrt(target[0] / bw) / sc
        self.mag_r = np.sqrt(target[1] / bw) / sc
        tic = np.interp(np.log2(PROJ_C), np.log2(AN_C), ic_of(target))
        r = ramp(PROJ_C, 180, 280, log=True)
        self.tic = np.clip((1 - r) * np.sinc(2 * PROJ_C * 0.18 / 343) + r * tic, -0.95, 0.95)
        self.tables = {}
        for n in STFT_WINDOWS:
            f = np.fft.rfftfreq(n, 1 / FS)
            lf = np.log2(np.maximum(f, 1.0))
            ml = np.interp(lf, np.log2(AN_C), self.mag_l)[:, None]
            mr = np.interp(lf, np.log2(AN_C), self.mag_r)[:, None]
            bins = [(int(np.searchsorted(f, c / 2 ** (1 / 6))), int(np.searchsorted(f, c * 2 ** (1 / 6))))
                    for c in PROJ_C]
            self.tables[n] = (ml, mr, bins, len(f))

    def one_window(self, s, n, ic_cmd):
        """s: (2, L_TOT)."""
        ml, mr, bins, nf = self.tables[n]
        Z = stft(s, fs=FS, window="hann", nperseg=n, noverlap=3 * n // 4)[2]  # (귀, 주파수, 시간)
        dphi = np.angle(Z[0] * np.conj(Z[1]))
        mean_phase = np.angle(Z[1]) + 0.5 * dphi
        u = np.abs(dphi) / np.pi
        gamma = np.ones(nf)
        for bi, (i0, i1) in enumerate(bins):
            sub = u[i0:i1].ravel()
            if sub.size == 0:
                continue
            step = max(1, int(np.ceil(sub.size / BRENT_MAX)))
            gamma[i0:i1] = solve_gamma(sub[::step][:BRENT_MAX], ic_cmd[bi])
        rows = gamma != 1.0  # u ** 1.0 == u인 행은 거듭제곱을 건너뛴다
        warped = u.copy()
        warped[rows] = u[rows] ** gamma[rows, None]
        half = 0.5 * np.sign(dphi) * np.pi * warped
        Z[0] = ml * np.exp(1j * (mean_phase + half))
        Z[1] = mr * np.exp(1j * (mean_phase - half))
        return istft(Z, fs=FS, window="hann", nperseg=n, noverlap=3 * n // 4)[1][:, :L_TOT]

    def project(self, comb):
        """comb: (L_TOT, 2). 반환: (s_stat (N, 2), 기록)."""
        s = comb.T.copy()
        ic_cmd = self.tic.copy()
        prev = None
        a, b = MARGIN + ms(100), MARGIN + ms(1800)
        for it in range(STFT_OUTER_ITERS):
            for n in STFT_WINDOWS:
                s = self.one_window(s, n, ic_cmd)
            seg = s[:, a:b].T
            S = np.fft.rfft(seg, NFFT_AN, axis=0)  # IC와 리플이 함께 쓴다
            got = ic_of(_band_stats_spec(S, PROJ_C, NFFT_AN))
            rip = _ripple_of(_fine_db_power(np.abs(S) ** 2, fine_grid(150, 8000), NFFT_AN))
            err = float(np.abs(got - self.tic)[PROJ_IC_SEL].max())
            ic_cmd = np.clip(ic_cmd + 0.8 * (self.tic - got), -0.97, 0.97)
            if prev is not None and prev - rip < 0.05 and err <= 0.03:
                break
            prev = rip
        info = {"outer_iters": it + 1, "ripple_db": rip, "ic_max_err_250_8k": err}
        return s[:, MARGIN:MARGIN + N].T.copy(), info


# ---------------------------------------------------------------- 초기 반사
XFADE = ms(2)


def mask_20_60(t0, win):
    """초기반사 마스크(기본 창에서 20~61.5ms)."""
    return gate_from(t0, win) * gate_cosine(t0, win.mask_end, win.full_end)


def flatten_gain(r, beta):
    """1ms 에너지의 요동을 줄이는 두 귀 공통 이득 (N, 1)."""
    p = uniform_filter1d(bp(r, "peak") ** 2, ms(1), axis=0, mode="constant").max(axis=1)
    ref = uniform_filter1d(p, ms(8), mode="constant")
    eps = p.max() * 1e-6 + 1e-30
    g = np.clip(((ref + eps) / (p + eps)) ** (beta / 2), 0.4, 1.6)
    return uniform_filter1d(g, ms(0.5))[:, None]


def make_allpass(rng):
    """1차 Schroeder 올패스 4~5단의 임펄스 응답(에너지 1)과 에너지 중심 지연(샘플)."""
    h = np.zeros(AP_LEN)
    h[0] = 1.0
    for d in rng.choice(AP_DELAYS, int(rng.integers(4, 6)), replace=False):
        g = rng.uniform(0.35, 0.55) * rng.choice([-1.0, 1.0])
        b, a = np.zeros(int(d) + 1), np.zeros(int(d) + 1)
        b[0], b[-1] = -g, 1.0
        a[0], a[-1] = 1.0, -g
        h = lfilter(b, a, h)
    h /= np.sqrt(np.sum(h ** 2))
    delay = int(round(float(np.sum(np.arange(AP_LEN) * h ** 2))))
    return h, delay


def allpass_aligned(x, h, delay):
    """선형 컨볼루션 뒤 에너지 중심 지연만큼 당겨 길이 N으로."""
    return fftconvolve(x, h[:, None], axes=0)[delay:delay + N]


def place(out, src, t0, src_ms, start_ms, stop_ms, fade_in=False, fade_out=False):
    """src의 t0+src_ms부터를 out의 t0+[start_ms, stop_ms)에 더한다. 페이드는 2ms 등전력(sin/cos)."""
    a, b = t0 + ms(start_ms), t0 + ms(stop_ms)
    s = t0 + ms(src_ms)
    piece = src[s:s + (b - a)].copy()
    u = 0.5 * np.pi * (np.arange(XFADE) + 0.5) / XFADE
    if fade_in:
        piece[:XFADE] *= np.sin(u)[:, None]
    if fade_out:
        piece[-XFADE:] *= np.cos(u)[:, None]
    out[a:b] += piece


def shifted_original_early(p, t0, ap_seed, flatten_beta, base_seed, idx, ceiling, hpf, win):
    """원본 반사를 옮긴 초기반사(t0+win.a~win.full_end, 시간 포락선 전). 반환: (er_raw, er_no_ap_raw, 기록).

    idx는 시드 번호, ceiling이 참이면 천장 방식(ceil), 아니면 지상 방식(shift)으로 배치한다.
    """
    xhp = p - zp(p, lambda f: 1.0 - ramp(f, 120.0, 150.0))
    hi = zp(xhp, lambda f: ramp(f, 400.0, 700.0))
    rel = rel_ms(t0)
    # 앞쪽 원본은 0: 올패스 이력과 지연 보상으로도 직접음(hi)과 15ms 전(lo)을 읽지 않는다
    hi_src = hi * ramp(rel, 5.0, 6.0)[:, None]
    lo_src = (xhp - hi) * ramp(rel, 15.0, 16.0)[:, None]
    fill_delays = {}

    def filled(src, piece_id, name):
        """채움/연장 조각용 별도 올패스(두 귀 공통)."""
        h, delay = make_allpass(np.random.default_rng([base_seed, ap_seed, 8, idx, piece_id]))
        fill_delays[name] = delay
        return allpass_aligned(src, h, delay)

    ref = np.zeros((N, 2))
    A, B, F = win.a, win.b, win.full_end
    X = min(A + 28.0, B - 5.0)
    if ceiling:
        place(ref, hi_src, t0, 5.0, A, A + 26.0, fade_out=True)
        place(ref, filled(hi_src, 0, "hi_extension"), t0, 5.0, A + 24.0, F, fade_in=True)
        place(ref, filled(lo_src, 1, "lo_fill"), t0, 18.0, A, A + 12.0, fade_out=True)
        place(ref, lo_src, t0, 15.0, A + 10.0, X, fade_in=True, fade_out=True)
        place(ref, filled(lo_src, 2, "lo_extension"), t0, 15.0, X - 2.0, B + 8.0, fade_in=True, fade_out=True)
    else:
        place(ref, hi_src, t0, 5.0, A, F)
        place(ref, filled(lo_src, 1, "lo_fill"), t0, 34.0, A, A + 12.0, fade_out=True)
        place(ref, lo_src, t0, 15.0, A + 10.0, F, fade_in=True)
    mask = mask_20_60(t0, win)
    ref *= mask

    # 4ms 밀도 평탄화와 1ms 평탄화를 올패스보다 먼저 한다
    e_mid = uniform_filter1d(np.mean(bp(ref, "mid") ** 2, axis=1), ms(4), mode="constant")
    ref_lvl = float(np.median(e_mid[t0 + ms(win.level_a):t0 + ms(win.level_b)]))
    g_env = np.clip(np.sqrt((ref_lvl + 1e-30) / (e_mid + ref_lvl * 1e-3 + 1e-30)), 0.15, 3.5)
    g_env = uniform_filter1d(g_env, ms(3), mode="nearest")[:, None]
    g_flat = flatten_gain(ref * g_env, flatten_beta)
    ref_pre = ref * g_env * g_flat * mask

    # 채널당 단일 LTI 올패스. ref_pre는 t0+win.a~win.full_end 밖이 0이라 당기거나 자를 때 잃는 것이 없다
    h, delay = make_allpass(np.random.default_rng([base_seed, ap_seed, 5, idx]))
    assert delay < t0
    er_pre = allpass_aligned(ref_pre, h, delay)
    lti_ild = np.abs(third_ild(er_pre, ILD_EARLY_C, NFFT_AN) - third_ild(ref_pre, ILD_EARLY_C, NFFT_AN))
    lti_ic = abs(broad_ic(bp(er_pre, "mid")) - broad_ic(bp(ref_pre, "mid")))

    er_raw = hp_causal(er_pre, hpf) * mask
    ref_raw = hp_causal(ref_pre, hpf) * mask
    span = g_env[t0 + ms(win.level_a):t0 + ms(win.level_b), 0]
    info = {"ap_seed": ap_seed, "flatten": flatten_beta, "allpass_delay_samples": delay,
            "density_gain_23_55_min_max": [float(span.min()), float(span.max())],
            "lti_ild_max_db": float(lti_ild.max()), "lti_ic_diff": float(lti_ic),
            "fill_allpass_delays": fill_delays}
    return er_raw, ref_raw, info


E1_FC = fine_grid(*E1_BAND)
THIRD_E1 = centers(-7, 9)  # 약 200Hz~8kHz
E1_NFFT = 1 << 16


def common_spectrum_dev(sig):
    """두 귀 합 전력 (PL+PR)/2의 1/24옥타브 스펙트럼 - 9점 이동평균(dB)."""
    L = fine_db(sig, E1_FC, E1_NFFT)
    s = 10 * np.log10((10 ** (L[:, 0] / 10) + 10 ** (L[:, 1] / 10)) / 2 + 1e-30)
    return s - smooth9(s[:, None])[:, 0]


def e1_apply(sig, gain, mask):
    """두 귀에 같은 영위상 크기 이득."""
    out = np.zeros((N, 2))
    out[:E1_NFFT] = np.fft.irfft(np.fft.rfft(sig, E1_NFFT, axis=0) * gain[:, None], E1_NFFT, axis=0)
    return out * mask


def third_ild(sig, cs, nfft=E1_NFFT):
    pl, pr, _ = band_stats(sig, cs, nfft)
    return 10 * np.log10((pl + 1e-30) / (pr + 1e-30))


def flatten_early_e1_common(early_env, t0, win, autocorr_goal=None, autocorr_goal_fn=None):
    """초기 성분 합 스펙트럼의 1/24옥타브 리플을 두 귀 공통 이득으로 줄인다.

    보정은 누적해 ±E1_MAX_DB로 제한하고 매번 원신호에 한 번만 적용한다. autocorr_goal이 있으면
    자기상관이 그 값 이하가 될 때까지도 반복한다.
    autocorr_goal_fn은 지연 평가용이다(autocorr_goal보다 우선). 호출하면 (대조군 청크의 자기상관 최댓값,
    청크 크기)를 차례로 내는 반복자를 주며, 판정에 필요할 때까지만 소비한다. 이때 기록의 autocorr_goal은
    관측한 최댓값(하한, 미평가면 None), autocorr_goal_seen은 평가한 대조군 수다.
    반환: (결과, 기록, 최종 이득). 최종 이득은 er_no_ap에 같은 처리를 하는 데 쓴다.
    """
    mask = mask_20_60(t0, win)
    f = np.fft.rfftfreq(E1_NFFT, 1 / FS)
    lf = np.log2(np.maximum(f, 1.0))
    edge = ramp(f, 160.0, 200.0) * (1.0 - ramp(f, 4000.0, 5000.0))
    ref = early_env * mask
    wa, wb = t0 + ms(win.a), t0 + ms(win.b)

    def gain_of(corr):
        return 10.0 ** (np.interp(lf, np.log2(E1_FC), corr) * edge / 20.0)

    chunks = None if autocorr_goal_fn is None else iter(autocorr_goal_fn())
    max_seen, seen = -np.inf, 0

    def ac_within(ac):
        """ac <= 목표(대조군 전체의 최댓값)인지."""
        nonlocal max_seen, seen
        if chunks is None:
            return autocorr_goal is None or ac <= autocorr_goal
        while not ac <= max_seen:
            chunk = next(chunks, None)
            if chunk is None:
                return False
            max_seen, seen = max(max_seen, chunk[0]), seen + chunk[1]
        return True

    cum = np.zeros(len(E1_FC))
    cur = ref
    dev = common_spectrum_dev(cur)
    first_rip = now_rip = float(np.std(dev))
    first_ac = now_ac = early_autocorr_max(cur, t0)
    iters = 0
    while iters < E1_ITERS:
        rip_ok = now_rip <= E1_RIPPLE_GOAL
        if rip_ok and ac_within(now_ac):
            break
        cand_corr = np.clip(cum - 0.5 * dev, -E1_MAX_DB, E1_MAX_DB)
        if np.abs(cand_corr - cum).max() < 1e-4:
            break
        cand = e1_apply(ref, gain_of(cand_corr), mask)
        cand_dev = common_spectrum_dev(cand)
        cand_rip = float(np.std(cand_dev))
        cand_ac = early_autocorr_max(cand, t0)
        if now_rip <= E1_RIPPLE_PASS and cand_rip > E1_RIPPLE_PASS:
            break
        if cand_rip >= now_rip and cand_ac >= now_ac:
            break
        last = now_rip - cand_rip < E1_MIN_GAIN and ac_within(now_ac)
        if last and cand_rip >= now_rip:
            break
        cur, dev, now_rip, now_ac, cum = cand, cand_dev, cand_rip, cand_ac, cand_corr
        iters += 1
        if last:
            break

    info = {"iters": iters, "ripple_before_db": first_rip, "ripple_after_db": now_rip,
            "autocorr_before": first_ac, "autocorr_after": now_ac,
            "autocorr_goal": autocorr_goal if chunks is None else (float(max_seen) if seen else None),
            "autocorr_goal_seen": None if chunks is None else seen,
            "cum_corr_min_db": float(cum.min()), "cum_corr_max_db": float(cum.max()),
            "ild_max_change_db": float(np.abs(third_ild(cur, THIRD_E1) - third_ild(ref, THIRD_E1)).max()),
            "early_ic_change": float(abs(broad_ic(bp(cur, "ic")[wa:wb]) - broad_ic(bp(ref, "ic")[wa:wb]))),
            "e1_energy_delta_20_50_db": db(energy(bp(cur, "mid"), wa, wb) / energy(bp(ref, "mid"), wa, wb))}
    return cur, info, gain_of(cum)


def early_norm(sig, t0, trans, win):
    """초기 창(기본 20~50ms) 500Hz~2kHz 에너지를 이론 포락선의 같은 구간 제곱합에 맞추는 배율."""
    got = energy(bp(sig, "mid"), t0 + ms(win.a), t0 + ms(win.b))
    return float(np.sqrt(trans["early_20_50_ref"] / max(got, 1e-30)))


# ---------------------------------------------------------------- 초기 반사 검증
ILD_EARLY_C = centers(-3, 9)      # 500Hz~8kHz
ILD_EARLY_LOW_C = centers(-7, -4)  # 약 200~400Hz


def _early_control_basis(sig, t0, win):
    """대조군이 공유하는 (길이, nfft, 평활 크기 스펙트럼, 시간 포락선)."""
    a, b = t0 + ms(win.a), t0 + ms(win.full_end)
    seg = sig[a:b]
    n, nfft = len(seg), 1 << 15
    f = np.fft.rfftfreq(nfft, 1 / FS)
    P = np.abs(np.fft.rfft(seg, nfft, axis=0)) ** 2
    cs = np.vstack([np.zeros((1, 2)), np.cumsum(P, axis=0)])
    lo = np.searchsorted(f, f / 2 ** (1 / 6), "left")
    hi = np.maximum(np.searchsorted(f, f * 2 ** (1 / 6), "right"), lo + 1)
    mag = np.sqrt(np.maximum((cs[hi] - cs[lo]) / (hi - lo)[:, None], 0))
    env = np.sqrt(np.maximum(uniform_filter1d(seg ** 2, ms(4), axis=0, mode="constant"), 0))
    return n, nfft, mag, env


def early_controls_chunk(sig, t0, idx, base_seed, start_k, stop_k, win, basis=None):
    """early_controls의 start_k <= k < stop_k 항목만 만든다. basis를 주면 sig 분석을 다시 하지 않는다."""
    n, nfft, mag, env = _early_control_basis(sig, t0, win) if basis is None else basis
    out = []
    for k in range(start_k, stop_k):
        rng = np.random.default_rng([base_seed, k, 7, idx])
        s = np.fft.irfft(np.fft.rfft(rng.standard_normal((nfft, 2)), axis=0) * mag, nfft, axis=0)[:n]
        s /= np.sqrt(np.mean(s ** 2, axis=0)) + 1e-30
        y = np.zeros((ms(100), 2))
        y[ms(win.a):ms(win.full_end)] = s * env
        out.append(y)
    return out


def early_controls(sig, t0, idx, base_seed, count, win):
    """sig와 1/3옥타브 평활 스펙트럼, 4ms 시간 포락선이 같은 독립 난수. 각 항목은 t0부터 100ms 조각."""
    return early_controls_chunk(sig, t0, idx, base_seed, 0, count, win)


def early_autocorr_max(sig, t0, already_sliced=False):
    """500Hz~4kHz, 지연 3~25ms 정규화 자기상관의 최대 절댓값(양귀 중 큰 값)."""
    x = bp(sig if already_sliced else sig[t0:t0 + ms(100)], "peak")
    nfft = next_fast_len(2 * len(x), True)
    r = np.fft.irfft(np.abs(np.fft.rfft(x, nfft, axis=0)) ** 2, nfft, axis=0)
    return float(np.max(np.abs(r[ms(3):ms(25) + 1] / (r[0] + 1e-30))))


def early_xcorr_max(dry_f_full, sig, t0, win, already_sliced=False):
    """150~700Hz의 dry t0+5~15ms와 초기반사의 지연 xcorr_lo~xcorr_hi(기본 12~18ms) 정규화 상호상관 최댓값.

    dry_f_full은 전체 길이에서 이미 거른 배열이어야 한다(직접음 시작의 경계 오차 방지).
    """
    a = dry_f_full[t0 + ms(5):t0 + ms(15)]
    ea = np.sum(a ** 2, axis=0)
    sig_f = bp(sig if already_sliced else sig[t0:t0 + ms(100)], "xc")
    # (지연, 귀, 시간) 뷰. 시간축을 마지막에 원래 보폭 그대로 두어야 지연별 np.sum과 합산 순서가 같다
    windows = sliding_window_view(sig_f[ms(5) + ms(win.xcorr_lo):ms(15) + ms(win.xcorr_hi)], len(a), axis=0)
    v = np.abs(np.sum(a.T * windows, axis=-1)) / np.sqrt(ea * np.sum(windows ** 2, axis=-1) + 1e-30)
    return float(np.fmax.reduce(v.max(axis=1), initial=0.0))  # NaN인 지연은 건너뛴다



# ---------------------------------------------------------------- 전이 이론(기본 창에서 40~58ms)
def solve_transition(early_db, tail_db, cfg):
    """a~b ms 적분 = early_db, b ms+ 적분 = tail_db가 되는 초기 밀도와 후기 배율(기본 a=20, b=50)."""
    win = cfg.window
    L = N - T0_REF
    t_s = np.arange(L) / FS
    fade_t = FADE[T0_REF:, 0]
    gate_t = ramp(t_s * 1000.0, win.a, win.a + GATE_FADE_MS)
    fin_t = np.sin(np.pi / 2.0 * np.clip((t_s * 1000.0 - win.fin_a) / (win.fin_b - win.fin_a), 0.0, 1.0))
    P_late_norm = (10.0 ** (np.maximum(envelope_db_for(t_s, cfg), -300.0) / 10.0)) * (fin_t ** 2) * (gate_t ** 2) * (fade_t ** 2)
    r_trans = ramp(t_s, win.trans_a / 1000.0, win.trans_b / 1000.0)
    at58 = float(np.interp(win.trans_b / 1000.0, t_s, P_late_norm))
    has_build = win.build_end > 0.0
    build = np.sqrt(ramp(t_s * 1000.0, win.a, win.build_end)) if has_build else None

    def curves(v):
        P_early, scale_late = 10.0 ** v[0], 10.0 ** v[1]
        P_late_at_58 = scale_late * at58
        P_trans = 10.0 ** (((1.0 - r_trans) * 10.0 * np.log10(P_early)
                            + r_trans * 10.0 * np.log10(P_late_at_58)) / 10.0)
        late = scale_late * P_late_norm
        head = P_early * (gate_t ** 2)
        if has_build:
            head = head * (build ** 2)
        target = np.where(t_s < win.trans_a / 1000.0, head, np.where(t_s <= win.trans_b / 1000.0, P_trans, late))
        early = np.where(t_s >= win.mask_end / 1000.0, 0.0, np.maximum(target - late, 0.0))
        return target, late, early

    def residual(v):
        _, late, early = curves(v)
        total = early + late
        return np.array([db(total[ms(win.a):ms(win.b)].sum() / FS) - early_db,
                         db(total[ms(win.b):].sum() / FS) - tail_db])

    width_guess = 0.020 if has_build else 0.028  # 0.028은 비트 재현에 필요하다
    v = root(residual, np.array([np.log10(lin(early_db) / width_guess), np.log10(lin(tail_db) / 0.20)]),
             method="hybr", options={"xtol": 1e-14}).x
    for _ in range(500):  # 남은 오차는 교대 고정점으로 다듬는다
        err = residual(v)
        if np.abs(err).max() < 1e-10:
            break
        v = v - err / 10
    err = residual(v)
    if not np.abs(err).max() < 1e-8:
        raise RuntimeError(
            f"전이 비율 풀이 실패: early_db={early_db}, late_db={tail_db}, plateau_ms={cfg.plateau_ms}, "
            f"decay_t={cfg.decay_t}, 잔차 {err} dB. 이 조합은 {win.a}~{win.b}ms와 {win.b}ms+ 목표를 동시에 만족할 수 없습니다. "
            "권장 범위: early_db -7~-3, late_db -10~-4, plateau_ms 150~250, decay_t 0.5~1.0")

    target, late, early = curves(v)
    total = early + late
    P_early, scale_late = float(10.0 ** v[0]), float(10.0 ** v[1])
    amp = np.sqrt(early / P_early)
    head = t_s < win.trans_a / 1000.0
    amp[head] = build[head] if has_build else 1.0  # 시작 게이트는 초기반사 신호에 이미 들어 있다
    amp[t_s >= win.mask_end / 1000.0] = 0.0
    part = lambda a, b=L: db(total[a:b].sum() / FS)
    return {
        "early_db": early_db, "tail_db": tail_db, "P_early": P_early, "scale_late": scale_late,
        "residual_db": float(np.abs(err).max()),
        "pre50": float(total[:ms(50)].sum() / FS), "post50": float(total[ms(50):].sum() / FS),
        "post80": float(total[ms(80):].sum() / FS),
        "e50_160_expected_db": part(ms(win.b), ms(160)), "e160_expected_db": part(ms(160)),
        "e80_expected_db": part(ms(80)),
        "e80_250_expected_db": part(ms(80), ms(250)), "e250_500_expected_db": part(ms(250), ms(500)),
        "e500_plus_expected_db": part(ms(500)),
        "early_50_60": float(early[ms(win.b):ms(win.mask_end)].sum() / FS),
        "early_20_50_ref": float(np.sum(amp[ms(win.a):ms(win.b)] ** 2)),
        "t": t_s, "env_early_amp": amp, "P_target": target, "P_late": late,
    }


# ---------------------------------------------------------------- 음색 EQ
def air_e_db(cfg):
    """초기반사에 더하는 공기 흡수 곡선(EQ_C, dB). 쓰지 않으면 None."""
    if not cfg.air_max_db < 0.0:
        return None
    return cfg.air_max_db * ramp(EQ_C, cfg.air_start_hz, 16000.0, log=True)


def min_phase_fir(gain_db, taps=2048):
    nfft = 1 << 14
    f = np.fft.rfftfreq(nfft, 1 / FS)
    g = np.interp(np.log2(np.maximum(f, 1.0)), np.log2(EQ_C), gain_db)
    ceps = np.fft.irfft(g * np.log(10) / 20, nfft)
    w = np.zeros(nfft)
    w[0] = w[nfft // 2] = 1
    w[1:nfft // 2] = 2
    h = np.fft.irfft(np.exp(np.fft.rfft(ceps * w)), nfft)[:taps].copy()
    n = 256
    h[-n:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(n) / n)
    return h


def apply_fir(y, fir):
    return fftconvolve(y, fir[:, None], axes=0)[:N]


def update_eq(eq_e, eq_l, Ty, T0, E, L, Dd):
    """지상 9채널 평균 스펙트럼으로 초기 EQ를 먼저, 남은 편차를 후기 EQ(1옥타브 평활)에 배분한다."""
    k_db = np.mean(10 * np.log10(Ty[EQ_MID])) - np.mean(10 * np.log10(T0[EQ_MID]))
    need = T0 * lin(k_db) - Ty
    low = EQ_C < 112  # 63~100Hz는 부스트 금지

    def settle(g, limit):
        g = np.clip(g - g[EQ_MID].mean(), -limit, limit)
        g[low] = np.minimum(g[low], 0)
        return g

    new_e = settle(eq_e + 10 * np.log10(np.maximum(E + need, 0.1 * E) / E), EQ_EARLY_MAX)
    r = 10 * np.log10(E * lin(new_e - eq_e) / Dd)
    excess = np.maximum(r - (r[EQ_MID].mean() + EARLY_CAP_DB - 0.1), 0)
    new_e = np.clip(new_e - excess, -EQ_EARLY_MAX, EQ_EARLY_MAX)
    E_after = E * lin(new_e - eq_e)
    rest = need - (E_after - E)
    raw_l = eq_l + 10 * np.log10(np.maximum(L + rest, 0.1 * L) / L)
    new_l = settle(gaussian_filter1d(raw_l, sigma=1.0, mode="nearest"), EQ_LATE_MAX)
    r = 10 * np.log10(E_after / Dd)
    info = {"k_db": float(k_db), "early_over_direct_rel_mid_db": (r - r[EQ_MID].mean()).tolist()}
    return new_e, new_l, info


# ---------------------------------------------------------------- 캘리브레이션
def limit(dry, syn, t0, dref, win, peak=PEAK_20_50):
    """초기 창(기본 20~50ms)의 1ms 정점이 한계를 넘는 곳의 합성 성분만 두 귀 공통 이득으로 줄인다. 반환: (syn, 이득)."""
    a, b = t0 + ms(win.a), t0 + ms(win.b)
    total = np.ones(N)
    for _ in range(10):
        e = uniform_filter1d(bp(dry + syn, "peak") ** 2, ms(1), axis=0, mode="constant") * ms(1) / dref
        over = np.zeros(N)
        over[a:b] = np.max(e[a:b], axis=1) / lin(peak - 0.1)
        if over.max() <= 1:
            break
        g = np.maximum(1 / np.sqrt(np.maximum(over, 1)), 0.4)
        g = uniform_filter1d(minimum_filter1d(g, 2 * ms(1) + 1), ms(1))
        syn = syn * g[:, None]
        total *= g
    return syn, total[:, None]


def channel_targets(global_trim_db, cfg):
    """13채널 공통 목표(직접음 대비)."""
    tail_db = cfg.late_db + global_trim_db
    return {"E": lin(cfg.early_db), "T_tail": lin(tail_db), "low": lin(tail_db) * lin(cfg.low_rel_db),
            "e20_50_db": cfg.early_db, "tail_50_plus_db": tail_db}


def calibrate(dry, early, main_part, low_part, t0, tg, D, Dlo, dref, trans, win, peak=PEAK_20_50):
    """합산 출력 기준으로 초기(a~b ms), b ms+, 저역 이득을 맞춘다(기본 a=20, b=50)."""
    Te, Tt = tg["E"] * D, tg["T_tail"] * D
    Tlo = tg["low"] * Dlo
    wa, wb, wc = t0 + ms(win.a), t0 + ms(win.b), t0 + ms(160)

    E2 = energy(bp(early, "mid"), wa, wb)
    if not E2 > 1e-30:
        raise RuntimeError("초기반사 에너지가 없습니다. --early-mode synthetic을 사용하세요")
    El = energy(bp(main_part, "mid"), wb, N)
    Elo = energy(bp(low_part, "low"), wb, N)
    theory_e = np.sqrt(trans["P_early"] * D / FS)
    theory_l = np.sqrt(trans["scale_late"] * D / FS)
    g_e, g_l = theory_e, theory_l
    g_lo = g_l * np.sqrt(Tlo / max(energy(bp(g_l * low_part, "low"), wb, N), 1e-30))
    g_e_max = 3 * np.sqrt(Te / E2)

    def step(want, got, own):
        return float(np.clip(np.sqrt(max(1 + (want - got) / (own + 1e-30), 0.05)), 0.8, 1.25))

    for i in range(80):
        raw_syn = g_e * early + g_l * main_part + g_lo * low_part
        syn, lim_gain = limit(dry, raw_syn, t0, dref, win, peak)
        y = (dry + syn) * FADE
        m = bp(y, "mid")
        Ae, At = energy(m, wa, wb), energy(m, wb, N)
        Alo = energy(bp(y, "low"), wb, N)
        converged = max(abs(db(Ae / Te)), abs(db(At / Tt))) < 0.03 and abs(db(Alo / Tlo)) < 0.15
        if converged or i == 79:  # 반환 이득과 y가 항상 같은 상태가 되도록 마지막 회는 갱신하지 않는다
            break
        g_e = min(g_e * step(Te, Ae, g_e ** 2 * E2) ** 0.7, g_e_max)
        g_l *= step(Tt, At, g_l ** 2 * El) ** 0.7
        g_lo *= step(Tlo, Alo, g_lo ** 2 * Elo) ** 0.7

    unlimited = energy(bp((dry + raw_syn) * FADE, "mid"), wa, wb)
    info = {
        "gain_early": float(g_e), "gain_late": float(g_l), "gain_low": float(g_lo),
        "converged": bool(converged), "iterations": i + 1,
        "err_20_50_db": db(Ae / Te), "err_50_plus_db": db(At / Tt),
        "err_50_160_db": db(energy(m, wb, wc) / D) - trans["e50_160_expected_db"],
        "err_160_db": db(energy(m, wc, N) / D) - trans["e160_expected_db"],
        "err_low_db": db(Alo / Tlo),
        "limiter_reduction_db": db(unlimited / Ae), "peak_20_50_db": peak_20_50(y, t0, dref, win),
        "g_early_rel_theory_db": db((g_e / theory_e) ** 2),
        "g_late_rel_theory_db": db((g_l / theory_l) ** 2),
    }
    parts = (g_e * early * FADE, (g_l * main_part + g_lo * low_part) * FADE)
    early_final = g_e * early * lim_gain * FADE
    return y, parts, early_final, (g_e, g_l, g_lo), info, lim_gain


# ---------------------------------------------------------------- 채널 배치
class ChannelPlan:
    """레이아웃과 활성 방향 채널에서 만든 처리 순서와 묶음. 기본 9.1.4에서는 모듈 상수와 같은 순서다."""

    def __init__(self, layout, speakers):
        self.layout = layout
        self.active = [s.name for s in speakers]
        self.spk = {s.name: s for s in speakers}
        self.az = {s.name: s.az_deg for s in speakers}
        self.el = {s.name: s.el_deg for s in speakers}
        self.role = {s.name: s.role for s in speakers}
        self.seed_id = {s.name: layouts.canonical_seed_id(s.name) for s in speakers}
        self.ground = [c for c in self.active if self.role[c] != "ceiling"]
        self.ceil = [c for c in self.active if self.role[c] == "ceiling"]
        if not self.ground:
            self.ground, self.ceil = list(self.active), []
        groups = layouts.group_pairs(speakers)
        self.fit_groups = [[s.name for s in g] for g in groups]
        self.lr_pairs = [(g[0].name, g[1].name) for g in groups if len(g) == 2]
        self.has_front_pair = "FL" in self.active and "FR" in self.active

    def pair(self, x, c):
        """(N, 2) 두 귀 신호. 인접 트랙이면 원본과 같은 뷰를 돌려준다."""
        s = self.spk[c]
        if s.right_idx == s.left_idx + 1:
            return x[:, s.left_idx:s.left_idx + 2]
        return np.ascontiguousarray(x[:, [s.left_idx, s.right_idx]])

    def is_center(self, c):
        return self.role[c] == "center"

    def hpf(self, c):
        return 170 if self.is_center(c) else 120

    def mid_pair_order(self):
        """(전방 쌍, 측후방 쌍, 나머지 쌍). 측후방 쌍은 실행 중에 직접음 ILD 순으로 다시 정렬한다."""
        front = [p for p in self.lr_pairs if self.role[p[0]] == "front"]
        side_names = [("BL", "BR"), ("WL", "WR"), ("SL", "SR")]
        side = [p for p in side_names if p in self.lr_pairs]
        side += [p for p in self.lr_pairs if self.role[p[0]] == "side_rear" and p not in side]
        ceil_names = [("TFL", "TFR"), ("TSL", "TSR"), ("TBL", "TBR")]
        rest = [p for p in ceil_names if p in self.lr_pairs]
        rest += [p for p in self.lr_pairs if p not in front and p not in side and p not in rest]
        return front, side, rest


# ---------------------------------------------------------------- 시드 평가 워커(Windows spawn)
_WORKER_KEYS = ("cfg", "plan", "t0s", "target", "nfft_raw", "KF", "D", "trans_base")
_WORKER = None


def _seed_worker_init(state):
    global _WORKER
    worker = object.__new__(Synth)
    worker.__dict__.update(state)
    worker.projector = Projector(state["target"])
    worker.proj_info = {}
    _WORKER = worker


def _stat_worker(task):
    c, seed = task
    s = _WORKER.make_stat(c, seed)
    return s, _WORKER.proj_info[f"{c}:{seed}"]


def _seed_worker(task):
    """(채널, 시드, low_repr, s_stat). s_stat이 있으면 점수만 계산한다."""
    c, seed, low_repr, s_stat = task
    _WORKER.low_repr = low_repr
    if s_stat is not None:
        return None, None, _WORKER.score(c, s_stat)
    s, info = _stat_worker((c, seed))
    return s, info, _WORKER.score(c, s)


# ---------------------------------------------------------------- 합성 준비
class Synth:
    """채널별 직접음, HRTF 기저, 초기, 후기 원신호."""

    def __init__(self, x, t0s, cfg, plan, early_modes, reference_lock=False, progress=None):
        self.x, self.t0s = x, t0s
        self.cfg, self.plan, self.early_modes = cfg, plan, early_modes
        self.log = progress if progress is not None else (lambda message: None)
        self.trans_base = solve_transition(cfg.early_db, cfg.late_db, cfg)  # 시드 점수용 후기 이론
        active = plan.active
        self.dry, self.ild_info, self.lp_info, self.kernels = {}, {}, {}, {}
        self.D, self.Dlo, self.dref, self.res = {}, {}, {}, {}
        self.dry_raw, self.dry_low, self.low_gains, self.mid_gains = {}, {}, {}, {}
        for c in active:
            t0 = t0s[c]
            self.log(f"  직접음 {c}")
            self.dry_raw[c], xhp = split_direct(plan.pair(x, c), t0)
            _, self.ild_info[c], self.low_gains[c] = correct_low_ild(self.dry_raw[c], t0, plan.az[c],
                                                                     plan.is_center(c))
            self.mid_gains[c] = np.zeros(2)
            self.update_dry(c)
            self.dry_low[c] = self.dry[c]  # 저역 단독 보정 기준
            self.kernels[c] = kernel_of(xhp, t0)  # 원본에서 뽑으므로 update_dry 뒤에도 그대로
        target, self.target_mode = self.make_target()
        self.target = target
        self.w, self.winfo = fit_weights(self.kernels, target, plan)
        self.projector = Projector(target)
        self.nfft_raw = next_fast_len(L_TOT + KPAD + 512, True)
        K = np.stack([self.kernels[c] for c in active], 1) * np.sqrt(self.w)[None, :, None]  # (탭, 버스, 귀)
        self.KF = np.fft.rfft(K, self.nfft_raw, axis=0)
        self._early, self._shelf = {}, {}
        self.stats, self.proj_info = {}, {}
        self.scores = {c: {} for c in active}
        self.seeds, self.seed_info = {}, {}
        # low_repr는 select_seeds()가 seed 0의 s_stat을 만든 뒤 확정한다
        self._reference_lock = reference_lock
        self.low_repr, self.low_repr_mode, self.low_repr_estimate = LOW_REPR, "default", None

    def make_target(self):
        """후기 크기/IC 목표. 반향이 있는 지상 채널 -> 전체 유효 채널 -> HRTF 커널 순으로 쓴다."""
        x, t0s, plan = self.x, self.t0s, self.plan

        def valid(c):
            t0 = t0s[c]
            m = bp(plan.pair(x, c), "mid")
            return db(energy(m, t0 + ms(30), t0 + ms(150)) / max(energy(m, 0, t0 + ms(5)), 1e-30)) >= -25.0

        usable = [c for c in plan.active if valid(c)]
        chosen = [c for c in plan.ground if c in usable]
        mode = "ground"
        if not chosen:
            chosen, mode = usable, "all_valid"
        target = [np.zeros(len(AN_C)) for _ in range(3)]
        if chosen:
            for c in chosen:
                st = band_stats(segment(plan.pair(x, c), t0s[c] + ms(30), t0s[c] + ms(300), ms(10)))
                for i in range(3):
                    target[i] += st[i] / len(chosen)
            return target, mode

        groups = plan.fit_groups
        v = area_weights(plan)
        M = np.array([[1.0 if c in p else 0.0 for p in groups] for c in plan.active])
        w = M @ v
        w = w / w.sum()
        pl, pr = np.zeros(len(AN_C)), np.zeros(len(AN_C))
        for i, c in enumerate(plan.active):
            st = band_stats(self.kernels[c])
            pl += w[i] * st[0]
            pr += w[i] * st[1]
        return [pl, pr, np.sinc(2 * AN_C * 0.18 / 343) * np.sqrt(pl * pr)], "kernel_fallback"

    def choose_low_repr(self, reference_lock, seed0_map):
        """시드 평가용 g_lo / g_l. 입력 추정 중앙값이 [1.2, 2.7] 밖일 때만 추정값을 쓴다."""
        ratios = []
        for c in self.plan.active:
            t0 = self.t0s[c]
            _, low = self.normalize(c, *self.shelf_hp(c, seed0_map[c]))
            e_low = energy(bp(low * late_mask(t0, self.cfg), "low"), t0 + ms(self.cfg.window.b), N)
            g_l = np.sqrt(self.trans_base["scale_late"] * self.D[c] / FS)
            t_lo = lin(self.cfg.late_db) * lin(self.cfg.low_rel_db) * self.Dlo[c]
            ratios.append(float(np.sqrt(t_lo / max(e_low, 1e-30)) / g_l))
        estimate = float(np.median(ratios))
        self.low_repr, self.low_repr_mode, self.low_repr_estimate = LOW_REPR, "default", estimate
        if reference_lock:  # 기준 입력(정규화 불필요, 9.1.4, 기본 프로필)은 검증된 기본값을 고정한다
            self.low_repr_mode = "reference_fixed"
        elif np.isfinite(estimate) and not 1.2 <= estimate <= 2.7:
            self.low_repr, self.low_repr_mode = float(np.clip(estimate, 0.5, 4.0)), "estimated"

    def fir_direct(self, c, mid_gains):
        """dry_raw에 저역+중역 합산 FIR을 한 번 적용."""
        if not (np.any(self.low_gains[c]) or np.any(mid_gains)):
            return self.dry_raw[c]
        return apply_fir_zero_phase(self.dry_raw[c], ild_fir_combined(self.low_gains[c], mid_gains))

    def update_dry(self, c):
        """합산 FIR -> 120Hz 재분할 -> 꼬리 감쇠 -> 기준 에너지."""
        t0 = self.t0s[c]
        dry_ild = self.fir_direct(c, self.mid_gains[c])
        dry_re = resplit_120(dry_ild, t0)
        self.dry[c], self.lp_info[c] = damp_lp_tail(c, dry_re, dry_ild, self.plan.pair(self.x, c), t0)
        m = bp(self.dry[c], "mid")
        self.D[c] = energy(m, 0, t0 + ms(5))
        self.res[c] = energy(m, t0 + ms(5), t0 + ms(20)) / self.D[c]
        self.Dlo[c] = energy(bp(self.dry[c], "low"), 0, t0 + ms(15))
        self.dref[c] = energy(bp(self.dry[c], "peak"), 0, t0 + ms(5))

    def fit_mid(self, c, target_db):
        """t0+5ms까지의 500Hz~2kHz 귀별 이득이 target_db가 되는 명령 이득."""
        end = self.t0s[c] + ms(5)
        base = ear_mid(self.fir_direct(c, np.zeros(2)), 0, end)
        cmd = np.array(target_db, dtype=float)
        for _ in range(3):
            got = 10 * np.log10(ear_mid(self.fir_direct(c, cmd), 0, end) / base)
            err = target_db - got
            if np.abs(err).max() < 0.003:
                break
            cmd = cmd + err
        return cmd

    def early(self, c, ap_seed, flatten_idx):
        key = (c, ap_seed, flatten_idx)
        if key not in self._early:
            plan = self.plan
            if self.early_modes[c] == "synthetic":
                from . import early_fallback  # 순환 import 방지
                dirs = {n: (plan.az[n], plan.el[n]) for n in plan.active}
                self._early[key] = early_fallback.synthetic_early(
                    c, self.kernels, self.winfo["weights"], plan.active, dirs, self.t0s[c], ap_seed,
                    EARLY_FLATTENS[flatten_idx], self.cfg.base_seed, self.cfg.window)
            else:
                self._early[key] = shifted_original_early(
                    plan.pair(self.x, c), self.t0s[c], ap_seed, EARLY_FLATTENS[flatten_idx], self.cfg.base_seed,
                    plan.seed_id[c], self.early_modes[c] == "ceil", plan.hpf(c), self.cfg.window)
        return self._early[key]

    def raw_comb(self, c, seed):
        """투영 전 단일 신호 (L_TOT, 2): HRTF 합산(280Hz 위) + 확산 상관 저역."""
        idx = self.plan.seed_id[c]
        nfft = self.nfft_raw
        f = np.fft.rfftfreq(nfft, 1 / FS)
        rng = np.random.default_rng([self.cfg.base_seed, seed, 1, idx])
        B = np.fft.rfft(rng.standard_normal((L_TOT + KPAD, len(self.plan.active))), nfft, axis=0)
        main = np.stack([np.sum(B * self.KF[:, :, ear], axis=1) for ear in range(2)], 1)
        rng = np.random.default_rng([self.cfg.base_seed, seed, 2, idx])
        ns = np.fft.rfft(rng.standard_normal((L_TOT + KPAD, 2)), nfft, axis=0)
        ic = np.sinc(2 * f * 0.18 / 343)  # 확산음장 IC, d=0.18m
        p, q = np.sqrt(np.clip((1 + ic) / 2, 0, 1)), np.sqrt(np.clip((1 - ic) / 2, 0, 1))
        low = np.stack([p * ns[:, 0] + q * ns[:, 1], p * ns[:, 0] - q * ns[:, 1]], 1)
        band = (f >= 180) & (f <= 225)
        scale = np.sqrt(np.sum(np.abs(main[band]) ** 2) / np.sum(np.abs(low[band]) ** 2))
        r = ramp(f, 180, 280, log=True)
        S = main * r[:, None] + scale * low * ((1 - r) * ramp(f, 120, 150))[:, None]
        return np.fft.irfft(S, nfft, axis=0)[KPAD:KPAD + L_TOT]

    def make_stat(self, c, seed):
        s, info = self.projector.project(self.raw_comb(c, seed))
        self.proj_info[f"{c}:{seed}"] = info
        return s

    def shelf_hp(self, c, s_stat, hpf=None):
        """동상 영위상 셸프(진폭 상보) 분해 뒤 HPF. 반환: (main, low)."""
        S = np.fft.rfft(s_stat, SHELF_NFFT, axis=0)
        low = np.fft.irfft(S * _SHELF_LOW, SHELF_NFFT, axis=0)[:len(s_stat)]
        main = np.fft.irfft(S * _SHELF_MAIN, SHELF_NFFT, axis=0)[:len(s_stat)]
        if hpf is None:
            hpf = self.plan.hpf(c)
        return hp_causal(main, hpf), hp_causal(low, hpf)

    def normalize(self, c, main, low):
        """main의 500Hz~2kHz 정상 상태 전력을 1로 맞추고 low에도 같은 배율을 쓴다."""
        dens = float(np.mean(bp(main, "mid")[self.t0s[c] + ms(100):int(1.9 * FS)] ** 2))
        return main / np.sqrt(dens), low / np.sqrt(dens)

    def late_stationary(self, c, seed, fir=None):
        if (c, seed) not in self._shelf:
            if (c, seed) not in self.stats:
                self.stats[c, seed] = self.make_stat(c, seed)
            self._shelf[c, seed] = self.shelf_hp(c, self.stats[c, seed])
        main, low = self._shelf[c, seed]
        if fir is not None:
            main, low = apply_fir(main, fir), apply_fir(low, fir)
        return self.normalize(c, main, low)

    def drop(self, c, seed):
        self.stats.pop((c, seed), None)
        self._shelf.pop((c, seed), None)

    def score(self, c, s_stat):
        """EQ 전, 대표 셸프 이득과 포락선을 적용한 후기의 플래토 구간비, 리플, 평활 밀도."""
        t0 = self.t0s[c]
        main, low = self.normalize(c, *self.shelf_hp(c, s_stat))
        s = (main + self.low_repr * low) * late_mask(t0, self.cfg)
        ev = plateau_eval(s, t0, self.trans_base["P_late"], self.cfg.window)
        violation = sum(max(abs(ev["seg_dev_db"][f]) - SEG_CH_TOL[f], 0) / SEG_CH_TOL[f] for f in PLAT_OCT_F)
        violation += max(ev["ripple_hi_max"] - 2.0, 0) / 2.0
        violation += max(ev["smooth_60_400_db"] - 2.5, 0) / 2.5
        penalty = (0.5 * ev["ripple_hi_mean"] + 0.3 * ev["ripple_lo_mean"]
                   + 0.2 * max(abs(v) for v in ev["taper_dev_db"].values()))
        return {"violation": float(violation), "penalty": float(penalty),
                "ripple_hi_mean": ev["ripple_hi_mean"], "ripple_hi_max": ev["ripple_hi_max"],
                "ripple_lo_mean": ev["ripple_lo_mean"], "smooth_60_400_db": ev["smooth_60_400_db"],
                "seg_dev_db": ev["seg_dev_db"], "taper_dev_db": ev["taper_dev_db"]}

    def pair_dev(self, stats):
        """FL+FR 후기 정상 상태(역보상) IC와 목표의 500Hz~8kHz 최대 편차."""
        s = np.zeros((N, 2))
        for c in ("FL", "FR"):
            main, low = self.normalize(c, *self.shelf_hp(c, stats[c]))
            s += (main + self.low_repr * low) * np.sqrt(self.D[c])
        t0 = min(self.t0s["FL"], self.t0s["FR"])
        return float(np.abs(late_ic(s, t0) - ic_of(self.target))[IC_HI].max())

    def evaluate(self, tasks, executor=None):
        """seed 0으로 low_repr를 정한 뒤 tasks의 (채널, 시드) 순서대로 (s_stat, 점수)를 낸다.

        seed 0의 s_stat은 한 번만 만들어 점수에도 쓴다. executor가 있으면 계산만 병렬이고 순서는 같다.
        """
        active = self.plan.active
        if executor is None:
            seed0_map = {c: self.make_stat(c, 0) for c in active}
        else:
            seed0_map = {}
            for c, (s, info) in zip(active, executor.map(_stat_worker, [(c, 0) for c in active])):
                seed0_map[c] = s
                self.proj_info[f"{c}:0"] = info
        self.choose_low_repr(self._reference_lock, seed0_map)
        if executor is None:
            for c, seed in tasks:
                s = seed0_map[c] if seed == 0 else self.make_stat(c, seed)
                yield s, self.score(c, s)
            return
        jobs = [(c, seed, self.low_repr, seed0_map[c] if seed == 0 else None) for c, seed in tasks]
        for (c, seed), (s, info, sc) in zip(tasks, executor.map(_seed_worker, jobs)):
            if seed == 0:
                s = seed0_map[c]
            else:
                self.proj_info[f"{c}:{seed}"] = info
            yield s, sc

    def select_seeds(self):
        """합격선 조기 종료 없이 전 시드를 평가한다. 선택한 시드의 s_stat만 남긴다."""
        joint = self.plan.has_front_pair
        singles = [c for c in self.plan.active if not (joint and c in ("FL", "FR"))]
        pool = range(self.cfg.seed_pool)
        tasks = [(c, seed) for seed in pool for c in ("FL", "FR")] if joint else []
        tasks += [(c, seed) for c in singles for seed in pool]
        if self.cfg.workers <= 1:
            self._pick_seeds(singles, self.evaluate(tasks))
            return
        seed0_tasks = [(c, 0) for c in self.plan.active]
        rest_tasks = [t for t in tasks if t[1] != 0]
        state = {k: getattr(self, k) for k in _WORKER_KEYS}
        try:
            with ProcessPoolExecutor(max_workers=min(self.cfg.workers, max(len(seed0_tasks), len(rest_tasks)), 61),
                                     initializer=_seed_worker_init, initargs=(state,)) as executor:
                self._pick_seeds(singles, self.evaluate(tasks, executor))
        except BrokenProcessPool as exc:
            raise RuntimeError("시드 평가 프로세스가 비정상 종료되었습니다(메모리 부족 등). "
                               "--workers 1로 다시 실행하세요") from exc

    def _pick_seeds(self, singles, results):
        """evaluate()의 결과를 같은 순서로 받아 채널별 시드를 고른다."""
        joint = self.plan.has_front_pair
        pool = range(self.cfg.seed_pool)
        if joint:
            best, devs = None, []
            for seed in pool:
                st = {}
                for c in ("FL", "FR"):
                    st[c], self.scores[c][seed] = next(results)
                dev = self.pair_dev(st)
                devs.append(dev)
                viol = sum(self.scores[c][seed]["violation"] for c in st)
                viol += max(dev - PHANTOM_IC_GOAL, 0) / PHANTOM_IC_GOAL
                pen = sum(self.scores[c][seed]["penalty"] for c in st)
                self.log(f"  FL/FR 시드 {seed}: 팬텀 IC 편차 {dev:.3f}, 위반 {viol:.3f}, 페널티 {pen:.3f}")
                key = (viol, pen, seed)
                if best is None or key < best[0]:
                    best = (key, seed, st)
            key, seed, st = best
            for c in ("FL", "FR"):
                self.seeds[c] = seed
                self.stats[c, seed] = st[c]
            self.seed_info["FL_FR"] = {"seed": seed, "predicted_max_dev": devs[seed], "tried": devs,
                                       "violation": key[0], "met_goal": key[0] == 0}
        for c in singles:
            best = None
            for seed in pool:
                s, sc = next(results)
                self.scores[c][seed] = sc
                self.log(f"  {c} 시드 {seed}: 위반 {sc['violation']:.3f}, 페널티 {sc['penalty']:.3f}")
                key = self.seed_key(c, seed)
                if best is None or key < best[0]:
                    best = (key, seed, s)
            self.seeds[c] = best[1]
            self.stats[c, best[1]] = best[2]
            self.log(f"  → {c} 시드 {best[1]} 선택")
        for _ in results:  # 생성기를 끝내 seed 0 임시 결과를 버린다
            pass

    def seed_key(self, c, seed):
        sc = self.scores[c][seed]
        if sc["violation"] == 0:
            return (0, sc["penalty"], seed)
        return (1, sc["violation"] + sc["penalty"], seed)


# ---------------------------------------------------------------- 렌더링
def rank(info, peak=PEAK_20_50):
    return (max(info["peak_20_50_db"] - peak, 0) + abs(info["err_20_50_db"])
            + 0.2 * max(info["limiter_reduction_db"] - 1.5, 0))


def step_ok(info, peak=PEAK_20_50):
    return (info["peak_20_50_db"] <= peak and abs(info["err_20_50_db"]) <= 0.2
            and info["limiter_reduction_db"] <= 1.5)


class Renderer:
    def __init__(self, syn):
        self.syn = syn
        self.plan = syn.plan
        self.eq_e, self.eq_l = np.zeros(len(EQ_C)), np.zeros(len(EQ_C))
        self.mid_target = {c: np.zeros(2) for c in self.plan.active}
        self.mid_log = []
        self.order_clamped = set()  # 직접음 ILD 순서 보호 상한에 걸린 쌍
        self.step = dict.fromkeys(self.plan.active, 0)  # flatten 단계
        self.ap_seed = dict.fromkeys(self.plan.active, 0)
        self.early_seed_log = []
        self.stuck = set()
        self.tried = {c: set() for c in self.plan.active}
        self.trim = 0.0  # 전 채널 trim은 쓰지 않는다
        self.cfg, self.log = syn.cfg, syn.log
        if self.cfg.is_default_profile:
            self.phantom_range, self.phantom_mid, self.peak = PHANTOM_E20_50_RANGE, PHANTOM_E20_50_MID, PEAK_20_50
        else:
            early = self.cfg.early_db
            self.phantom_range, self.phantom_mid = (early + 2.2, early + 2.6), early + 2.4
            self.peak = early + self.cfg.early_peak_rel_db
        self.tg = channel_targets(0.0, self.cfg)
        self.trans = solve_transition(self.cfg.early_db, self.cfg.late_db, self.cfg)
        self.res = {}
        self.eq_info, self.research_log = {}, {}
        self.e1_seed_fix_log = []

    def early_e1(self, c, ap_seed, flatten_idx):
        """EQ -> 전이 포락선 -> 20~50ms 정규화 -> 공통 E1 -> 재정규화. 반환: (er, er_no_ap, E1 기록, 생성 기록)."""
        syn, t0, trans = self.syn, self.syn.t0s[c], self.trans
        raw, noap, einfo = syn.early(c, ap_seed, flatten_idx)
        win = self.cfg.window
        air_db = air_e_db(self.cfg)
        fe = min_phase_fir(self.eq_e if air_db is None else self.eq_e + air_db)
        emask = mask_20_60(t0, win)
        amp = np.interp((np.arange(N) - t0) / FS, trans["t"], trans["env_early_amp"])[:, None]
        env = apply_fir(raw, fe) * emask * amp
        noap_env = apply_fir(noap, fe) * emask * amp
        sc = early_norm(env, t0, trans, win)
        env, noap_env = env * sc, noap_env * sc

        def goal_chunks():
            basis = _early_control_basis(env, t0, win)
            count = self.cfg.early_control_count
            for k in range(0, count, E1_CONTROL_CHUNK):
                controls = early_controls_chunk(env, t0, self.plan.seed_id[c], self.cfg.base_seed, k,
                                                min(k + E1_CONTROL_CHUNK, count), win, basis)
                yield max(early_autocorr_max(s, t0, True) for s in controls), len(controls)

        er, e1info, gain = flatten_early_e1_common(env, t0, win, autocorr_goal_fn=goal_chunks)
        noap_e1 = e1_apply(noap_env, gain, emask)
        sc = early_norm(er, t0, trans, win)
        return er * sc, noap_e1 * sc, e1info, einfo

    def one(self, c, si, seed, ap_seed=None):
        syn, t0, trans = self.syn, self.syn.t0s[c], self.trans
        fl = min_phase_fir(self.eq_l)
        early_e1, noap_e1, e1info, einfo = self.early_e1(c, self.ap_seed[c] if ap_seed is None else ap_seed, si)
        # 후기: 정상 상태(HPF, EQ, 정규화) -> 맨 마지막에 포락선
        main_eq, low_eq = syn.late_stationary(c, seed, fl)
        mask = late_mask(t0, self.cfg)
        y, parts, early_final, (g_e, g_l, g_lo), info, lim_gain = calibrate(
            syn.dry[c], early_e1, main_eq * mask, low_eq * mask, t0, self.tg,
            syn.D[c], syn.Dlo[c], syn.dref[c], trans, self.cfg.window, self.peak)
        info.update(early_step=si, late_seed=seed, early=einfo, e1=e1info)
        self.tried[c].add(seed)
        return {"y": y, "parts": parts, "early_final": early_final, "info": info,
                "noap_final": g_e * noap_e1 * lim_gain * FADE,
                "unit": main_eq + (g_lo / g_l) * low_eq, "g_l": g_l, "low_ratio": g_lo / g_l}

    def render(self, c):
        found = []
        tries = 1 if c in self.stuck else len(EARLY_FLATTENS)
        for k in range(tries):
            si = (self.step[c] + k) % len(EARLY_FLATTENS)  # 올패스 시드는 고정, flatten만 바꾼다
            found.append(self.one(c, si, self.syn.seeds[c]))
            if step_ok(found[-1]["info"], self.peak):
                break
        else:
            self.stuck.add(c)  # 전 단계를 시도해도 미달이면 이후에는 최선 단계만 쓴다
        best = min(found, key=lambda r: rank(r["info"], self.peak))
        self.step[c] = best["info"]["early_step"]
        self.res[c] = best

    def render_many(self, chs, label):
        for c in chs:
            self.log(f"  {label} {c}")
            self.render(c)

    def eq_pass(self):
        """현재 지상 9채널 결과로 EQ를 갱신한다."""
        syn = self.syn
        acc = [np.zeros(len(EQ_C)) for _ in range(5)]
        ground = self.plan.ground
        for c in ground:
            t0 = syn.t0s[c]
            g = np.zeros(N)
            g[:t0 + ms(4)] = 1
            g[t0 + ms(4):t0 + ms(5)] = 0.5 + 0.5 * np.cos(np.pi * np.arange(ms(1)) / ms(1))
            r = self.res[c]
            for i, sig in enumerate((r["y"], self.plan.pair(syn.x, c), r["parts"][0], r["parts"][1],
                                     syn.dry[c] * g[:, None])):
                acc[i] += spectrum(sig) / len(ground)
        air_db = air_e_db(self.cfg)
        if air_db is not None:  # 공기 흡수는 의도한 감쇠이므로 EQ가 되돌리지 않게 흡수 전 값으로 본다
            e_nc = acc[2] / lin(air_db)
            acc[0] += e_nc - acc[2]
            acc[2] = e_nc
        self.eq_e, self.eq_l, self.eq_info = update_eq(self.eq_e, self.eq_l, *acc)

    def shortfall(self, y, c):
        """(미달 항목 수, 허용치 대비 초과 합)."""
        ev = plateau_eval(y, self.syn.t0s[c], self.trans["P_target"], self.cfg.window)
        over = [(abs(ev["seg_dev_db"][f]) - SEG_CH_TOL[f]) / SEG_CH_TOL[f] for f in PLAT_OCT_F]
        over.append((ev["ripple_hi_max"] - 2.0) / 2.0)
        over.append((ev["smooth_60_400_db"] - 2.5) / 2.5)
        bad = [v for v in over if v > 0]
        return (len(bad), float(sum(bad)))

    def research(self):
        """EQ 수렴 뒤 미달 채널만 선택 점수 순의 미시도 시드로 한 번 더 찾는다."""
        syn = self.syn
        for c in self.plan.active:
            score = first = self.shortfall(self.res[c]["y"], c)
            if score[0] == 0:
                continue
            best_rank = rank(self.res[c]["info"], self.peak)
            order = sorted(range(self.cfg.seed_pool), key=lambda s: syn.seed_key(c, s))
            before = syn.seeds[c]
            count = 0
            for seed in order:
                if seed in self.tried[c]:
                    continue
                if count >= RESEARCH_SEEDS:
                    break
                made = (c, seed) not in syn.stats
                if made:
                    syn.stats[c, seed] = syn.make_stat(c, seed)
                if self.plan.has_front_pair and c in ("FL", "FR"):
                    other = "FR" if c == "FL" else "FL"
                    st = {c: syn.stats[c, seed], other: syn.stats[other, syn.seeds[other]]}
                    if syn.pair_dev(st) > PHANTOM_IC_GOAL:
                        if made:
                            syn.drop(c, seed)
                        continue
                count += 1
                self.log(f"  재탐색 {c} 시드 {seed}")
                r = self.one(c, self.step[c], seed)
                s = self.shortfall(r["y"], c)
                if s < score and rank(r["info"], self.peak) <= best_rank + 0.05:
                    syn.drop(c, syn.seeds[c])
                    score, syn.seeds[c] = s, seed
                    self.res[c] = r
                else:
                    syn.drop(c, seed)
                if score[0] == 0:
                    break
            self.research_log[c] = {"seed_before": before, "seed_after": syn.seeds[c], "tried": count,
                                    "misses_before": first[0], "misses_after": score[0]}

    def fix_e1_seeds(self, label):
        """E1 보정이 남거나 step_ok 미달인 비-FL/FR 채널만 다른 올패스 시드를 찾는다. iters 0이고 step_ok면 즉시 채택."""
        def ok(info):
            return step_ok(info, self.peak)

        def key(r):
            i = r["info"]
            ild = i["e1"]["ild_max_change_db"]
            return (int(not ok(i)) + int(ild > 0.5), ild, rank(i, self.peak))

        for c in self.plan.active:
            if self.plan.has_front_pair and c in ("FL", "FR"):
                continue
            info0 = self.res[c]["info"]
            left_iters, step_bad = info0["e1"]["iters"] > 0, not ok(info0)
            if not (left_iters or step_bad):
                continue
            reason = "both" if left_iters and step_bad else "e1_iters" if left_iters else "step_ok"
            seed, si0 = self.syn.seeds[c], self.step[c]
            old_ap, old = self.ap_seed[c], self.res[c]
            best_r, best_ap, found = old, old_ap, False
            for ap in range(1, self.cfg.early_ap_seed_pool):
                if ap == old_ap:
                    continue
                self.log(f"  {label} E1 시드 탐색 {c} 올패스 {ap}")
                r = self.one(c, si0, seed, ap_seed=ap)
                if not ok(r["info"]):
                    cands = [r] + [self.one(c, si, seed, ap_seed=ap)
                                   for si in range(len(EARLY_FLATTENS)) if si != si0]
                    r = min(cands, key=lambda v: (not ok(v["info"]), rank(v["info"], self.peak)))
                if r["info"]["e1"]["iters"] == 0 and ok(r["info"]):
                    best_r, best_ap, found = r, ap, True
                    break
                if key(r) < key(best_r):
                    best_r, best_ap = r, ap
            if best_r is not old:
                self.ap_seed[c], self.res[c] = best_ap, best_r
                self.step[c] = best_r["info"]["early_step"]
                self.stuck.discard(c)
            self.e1_seed_fix_log.append({
                "label": label, "channel": c, "reason": reason, "ap_before": old_ap, "ap_after": best_ap,
                "lim_before": old["info"]["limiter_reduction_db"],
                "lim_after": best_r["info"]["limiter_reduction_db"],
                "iters_before": old["info"]["e1"]["iters"], "iters_after": best_r["info"]["e1"]["iters"],
                "ild_before": old["info"]["e1"]["ild_max_change_db"],
                "ild_after": best_r["info"]["e1"]["ild_max_change_db"], "found_zero_iter": found})

    def select_fl_fr_early_seeds(self, flatten_idx_fl=0, flatten_idx_fr=0, label="초기"):
        """FL/FR 올패스 시드 12x12 조합을 팬텀 20~50ms, 정점, 리미터로 고른다."""
        syn, trans = self.syn, self.trans
        win = self.syn.cfg.window
        prefer_e1 = not self.cfg.uses_legacy_early
        idx = {"FL": flatten_idx_fl, "FR": flatten_idx_fr}
        mids, pk, red, iters, ild = {}, {}, {}, {}, {}
        for c, fi in idx.items():
            t0 = syn.t0s[c]
            wa, wb = t0 + ms(win.a), t0 + ms(win.b)
            gain = np.sqrt(trans["P_early"] * syn.D[c] / FS)
            mids[c], pk[c], red[c], iters[c], ild[c] = [], [], [], [], []
            for s in range(self.cfg.early_ap_seed_pool):
                self.log(f"  {label} {c} 올패스 시드 {s}")
                er, _, e1info, _ = self.early_e1(c, s, fi)
                iters[c].append(e1info["iters"])
                ild[c].append(e1info["ild_max_change_db"])
                e_c = gain * er * FADE
                _, lim_g = limit(syn.dry[c], e_c, t0, syn.dref[c], win, self.peak)
                e_unlim = energy(bp(syn.dry[c] + e_c, "mid"), wa, wb)
                e_lim = energy(bp(syn.dry[c] + e_c * lim_g, "mid"), wa, wb)
                red[c].append(db(e_unlim / max(e_lim, 1e-30)))
                pk[c].append(peak_20_50((syn.dry[c] + e_c * lim_g) * FADE, t0, syn.dref[c], win))
                mids[c].append(bp(e_c, "mid"))

        t0 = min(syn.t0s["FL"], syn.t0s["FR"])
        d_ph = energy(bp(syn.dry["FL"] + syn.dry["FR"], "mid"), 0, t0 + ms(5))
        lo, hi = self.phantom_range
        combos = []
        for sl in range(self.cfg.early_ap_seed_pool):
            for sr in range(self.cfg.early_ap_seed_pool):
                e = db(energy(mids["FL"][sl] + mids["FR"][sr], t0 + ms(win.a), t0 + ms(win.b)) / d_ph)
                key = (max(pk["FL"][sl] - self.peak, 0) + max(pk["FR"][sr] - self.peak, 0),
                       max(red["FL"][sl] - 1.5, 0) + max(red["FR"][sr] - 1.5, 0),
                       max(pk["FL"][sl], pk["FR"][sr]), abs(e - self.phantom_mid), sl, sr)
                if prefer_e1:  # E1 보정이 귀 균형을 해치거나 남는 조합은 뒤로 미룬다
                    key = (int(max(ild["FL"][sl], ild["FR"][sr]) > 0.5),
                           int(max(iters["FL"][sl], iters["FR"][sr]) > 0), *key)
                combos.append((key, e))
        inside = [v for v in combos if lo <= v[1] <= hi]
        if inside:
            key, e = min(inside, key=lambda v: v[0])
        else:
            key, e = min(combos, key=lambda v: (min(abs(v[1] - lo), abs(v[1] - hi)), v[0]))
        sl, sr = key[-2], key[-1]
        self.ap_seed["FL"], self.ap_seed["FR"] = sl, sr
        self.stuck -= {"FL", "FR"}  # 시드가 바뀌면 flatten 단계를 다시 모두 시험한다
        self.early_seed_log.append({
            "label": label, "flatten_idx": [flatten_idx_fl, flatten_idx_fr], "selected_seeds": [sl, sr],
            "phantom_e20_50_db": e, "in_range": bool(lo <= e <= hi), "pk_db": [pk["FL"][sl], pk["FR"][sr]],
            "lim_red_db": [red["FL"][sl], red["FR"][sr]],
            "range_min_max_db": [min(v[1] for v in combos), max(v[1] for v in combos)]})
        if prefer_e1:
            self.early_seed_log[-1].update(e1_iters=[iters["FL"][sl], iters["FR"][sr]],
                                           e1_ild_db=[ild["FL"][sl], ild["FR"][sr]])
        self.log(f"  {label} FL/FR 올패스 시드 {sl}/{sr}, 팬텀 20~50ms {e:.2f} dB")

    def mid_ild_pass(self, label):
        """쌍 평균 500Hz~2kHz 총 ILD가 원본+0.45dB를 넘는 쌍만 직접음 ILD를 줄인다. 반환: 바뀐 채널."""
        syn, plan = self.syn, self.plan
        changed, log = [], {}

        def direct_pair(src, chs):
            return float(np.mean(
                [side_ild(ear_mid(src[c], 0, syn.t0s[c] + ms(5)), plan.az[c]) for c in chs]))

        front, side, rest = plan.mid_pair_order()
        side = sorted(side, key=lambda p: direct_pair(syn.dry_low, p))  # 저역 보정 후 직접음 ILD 오름차순
        for left, right in front + side + rest:
            data, now, orig = [], [], []
            for c in (left, right):
                i = ipsi_index(plan.az[c])
                j = 1 - i
                direct = syn.dry[c] * FADE
                d, r = ear_mid(direct), ear_mid(self.res[c]["y"] - direct)
                d0 = ear_mid(syn.dry_low[c] * FADE)
                now.append(db((d[i] + r[i]) / (d[j] + r[j])))
                orig.append(side_ild(ear_mid(plan.pair(syn.x, c)), plan.az[c]))
                data.append((d0[i], d0[j], r[i], r[j]))
            entry = {"tot_ild_now_db": float(np.mean(now)), "tot_ild_original_db": float(np.mean(orig))}
            key = f"{left}/{right}"
            log[key] = entry
            base_cap = MID_ILD_RED_MAX_DB - MID_CAP_SAFETY
            pair_cap_red = base_cap
            position = side.index((left, right)) if (left, right) in side else 0
            if position:  # 직접음 ILD 순서: 앞 쌍의 최종값 + 0.10dB 아래로 내려가지 않게 한다
                previous = side[position - 1]
                previous_final = direct_pair(syn.dry, previous)
                own_low = direct_pair(syn.dry_low, (left, right))
                pair_cap_red = min(pair_cap_red, max(0.0, own_low - (previous_final + 0.10)))
                entry.update(previous_pair="/".join(previous), previous_final_pair_db=previous_final,
                             own_low_pair_db=own_low, pair_cap_red_db=pair_cap_red)
                if pair_cap_red <= 0.01:
                    entry["action"] = "보정 없음(순서 보호)"
                    if entry["tot_ild_now_db"] > entry["tot_ild_original_db"] + MID_ILD_MARGIN_DB:
                        entry["clamped_by_order"] = True
                        self.order_clamped.add(key)
                    continue
            if entry["tot_ild_now_db"] <= entry["tot_ild_original_db"] + MID_ILD_MARGIN_DB:
                entry["action"] = "유지"
                continue
            g_i, g_c = [], []
            for (di, dc, ri, rc), target in zip(data, orig):
                r_tot = lin(target + MID_ILD_MARGIN_DB)
                s = di + dc
                ni = float(np.clip((r_tot * (s + rc) - ri) / (1.0 + r_tot), 0.05 * s, 0.95 * s))
                g_i.append(db(ni / di))
                g_c.append(db((s - ni) / dc))
            gi, gc = float(np.mean(g_i)), float(np.mean(g_c))
            entry["requested_ipsi_contra_db"] = [gi, gc]
            if gc <= 0:  # 직접음 ILD를 키우는 보정은 하지 않는다
                entry["action"] = "보정 없음(ILD 증가 방향)"
                continue
            cap_c = MID_CONTRA_MAX_DB - MID_CAP_SAFETY
            clamped = gc > cap_c
            gc = min(gc, cap_c)
            if gc - gi > pair_cap_red:
                if pair_cap_red < base_cap:
                    entry["clamped_by_order"] = True
                    self.order_clamped.add(key)
                Di, Dc = data[0][0] + data[1][0], data[0][1] + data[1][1]
                k = lin(-pair_cap_red)
                a_c = (Di + Dc) / (k * Di + Dc)  # 쌍 합 직접음 에너지 유지
                gi, gc, clamped = db(k * a_c), db(a_c), True
            il = ipsi_index(plan.az[left])
            old_i, old_c = self.mid_target[left][il], self.mid_target[left][1 - il]
            if gc - gi <= old_c - old_i:
                entry["action"] = "유지(기존 보정이 더 큼)"
                continue
            entry.update(action="적용", applied_ipsi_contra_db=[gi, gc], clamped=bool(clamped))
            for c in (left, right):
                target = np.zeros(2)
                target[ipsi_index(plan.az[c])], target[1 - ipsi_index(plan.az[c])] = gi, gc
                self.mid_target[c] = target
                syn.mid_gains[c] = syn.fit_mid(c, target)
                changed.append(c)
                if (left, right) in side:  # 다음 쌍의 상한이 이 쌍의 최종값을 쓰므로 바로 반영
                    syn.update_dry(c)
        self.mid_log.append({"pass": label, "pairs": log})
        return changed

    def build(self):
        syn = self.syn
        syn.select_seeds()
        plan = self.plan
        joint = plan.has_front_pair
        if joint:
            self.select_fl_fr_early_seeds(0, 0, "초기")
        self.render_many(plan.ground, "초기")
        for i in range(EQ_ITERS):
            self.eq_pass()
            self.render_many(plan.ground, f"EQ{i + 1}")
        self.render_many(plan.ceil, "천장")
        self.research()
        self.fix_e1_seeds("EQ후")

        if joint:
            t0 = min(syn.t0s["FL"], syn.t0s["FR"])
            e20_50 = metrics(self.res["FL"]["y"] + self.res["FR"]["y"], t0, self.cfg.window)["e_early_db"]
            lo, hi = self.phantom_range
            reselect = not lo <= e20_50 <= hi
            if not self.cfg.uses_legacy_early:
                reselect = reselect or any(self.res[c]["info"]["e1"]["ild_max_change_db"] > 0.5 for c in ("FL", "FR"))
            self.early_seed_log.append({"label": "EQ후 실측", "phantom_e20_50_db": e20_50, "reselect": reselect})
            if reselect:
                self.select_fl_fr_early_seeds(self.step["FL"], self.step["FR"], "EQ후 재선택")
                self.render_many(("FL", "FR"), "FL/FR 재렌더")

        changed = self.mid_ild_pass("1차")
        for c in changed:
            syn.update_dry(c)
        self.render_many(plan.active, "중역 ILD 1차")

        changed = self.mid_ild_pass("2차")
        if changed:
            for c in changed:
                syn.update_dry(c)
            self.eq_pass()
            self.render_many(plan.active, "중역 ILD 2차")

        self.fix_e1_seeds("최종 렌더 후")  # 뒤에 eq_pass를 실행하지 않는다
        out = np.zeros((N, plan.layout.n_channels))
        for c in plan.active:
            s = plan.spk[c]
            out[:, s.left_idx] = self.res[c]["y"][:, 0]
            out[:, s.right_idx] = self.res[c]["y"][:, 1]
        return out


# ---------------------------------------------------------------- 진입점
def apply_lfe(out, x, layout, lfe_info):
    """LFE와 레이아웃에 없는 트랙을 출력에 채운다(처리 대상 채널은 건드리지 않는다)."""
    used = {i for s in layout.speakers for i in (s.left_idx, s.right_idx)}
    for i in range(layout.n_channels):
        if i not in used:
            out[:, i] = x[:, i]
    sp = layout.lfe_speaker()
    if sp is None:
        return out
    cols = [sp.left_idx, sp.right_idx]
    mode = lfe_info["lfe_mode"]
    if mode == "passthrough":
        out[:, cols] = x[:, cols]
    elif mode == "scaled_fc_copy":
        fc = next(s for s in layout.speakers if s.name == "FC")
        out[:, cols] = out[:, [fc.left_idx, fc.right_idx]] * lfe_info["scale"]
    elif mode == "silent":
        out[:, cols] = 0.0
    else:
        raise ValueError(f"알 수 없는 lfe_mode: {mode}")
    return out


def run_core(x_48k: np.ndarray, t0s: dict[str, int] | None = None, config: ShapeConfig | None = None,
             progress: Callable[[str], None] | None = None, *, layout=None, early_modes=None,
             noise_floor_info=None, lfe_info=None, canonical_input: bool = True) -> CoreResult:
    """(98646, C) 48kHz, min t0 = 1149인 코어 BRIR을 셰이핑한다.

    layout을 생략하면 standard-32ch다. t0s를 생략하면 채널별 두 귀 onset 중 이른 값을 쓴다.
    early_modes(채널 -> shift/ceil/synthetic)를 생략하면, layout과 noise_floor_info도 없을 때는
    천장=ceil, 나머지=shift이고, 그 밖에는 자동 판정한다.
    canonical_input은 입력이 정규화(리샘플, 이동, 패딩) 없이 들어온 경우 참이다.
    """
    cfg = ShapeConfig() if config is None else config
    auto_early = layout is not None or noise_floor_info is not None
    layout = layouts.BUILTIN_LAYOUTS["standard-32ch"] if layout is None else layout
    x = np.array(x_48k, dtype=np.float64, order="C")  # 호출자 배열은 건드리지 않는다
    if x.shape != (N, layout.n_channels):
        raise ValueError(f"입력 shape은 ({N}, {layout.n_channels})여야 합니다: {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("입력에 NaN 또는 Inf가 있습니다")
    speakers = layout.active_speakers(x)
    if not speakers:
        raise ValueError("신호가 있는 방향 채널이 없습니다")
    plan = ChannelPlan(layout, speakers)
    if t0s is None:
        t0s = {c: min(onset(plan.pair(x, c)[:, 0]), onset(plan.pair(x, c)[:, 1])) for c in plan.active}
    else:
        t0s = {c: int(t0s[c]) for c in plan.active}
    lfe_info = layouts.analyze_lfe(x, layout) if lfe_info is None else lfe_info

    modes = {c: "ceil" if plan.role[c] == "ceiling" else "shift" for c in plan.active}
    if early_modes is None and auto_early:
        from . import early_fallback  # 순환 import 방지
        early_modes = early_fallback.classify_early_modes(
            x, speakers, t0s, noise_floor_info, cfg.early_db,
            target_width_ms=cfg.window.effective_width_ms)["modes"]
    for c, mode in (early_modes or {}).items():
        if c in modes:
            if mode not in ("shift", "ceil", "synthetic"):
                raise ValueError(f"{c}: 알 수 없는 early mode: {mode}")
            modes[c] = mode

    reference_lock = bool(canonical_input and cfg.is_default_profile and plan.active == ACTIVE
                          and min(t0s.values()) == 1149)
    syn = Synth(x, t0s, cfg, plan, modes, reference_lock, progress)
    ren = Renderer(syn)
    out = apply_lfe(ren.build(), x, layout, lfe_info)
    return CoreResult(
        out_f64=out, out_f32=out.astype(np.float32), t0s=t0s,
        late_seeds=syn.seeds, early_ap_seeds=ren.ap_seed, early_flatten_steps=ren.step,
        seed_info=syn.seed_info, seed_research=ren.research_log, e1_seed_fix_log=ren.e1_seed_fix_log,
        early_seed_selection=ren.early_seed_log, mid_ild_log=ren.mid_log,
        eq_info=dict(ren.eq_info, centers_hz=EQ_C.copy(), early_db=ren.eq_e, late_db=ren.eq_l),
        target=syn.target, hrtf_weights=syn.winfo,
        synthesis_info={c: ren.res[c]["info"] for c in plan.active},
        dry=syn.dry, dry_raw=syn.dry_raw, dry_low=syn.dry_low,
        low_gains=syn.low_gains, mid_gains=syn.mid_gains,
        low_ild_info=syn.ild_info, lp_tail_info=syn.lp_info, mid_target=ren.mid_target,
        proj_info=syn.proj_info, trans=ren.trans, tg=ren.tg, rendered=ren.res,
        config=cfg, plan=plan, x_core=x, D=syn.D, dref=syn.dref, early_modes=modes,
        target_mode=syn.target_mode, low_repr_used=syn.low_repr, low_repr_mode=syn.low_repr_mode,
        low_repr_estimate=syn.low_repr_estimate, lfe_info=lfe_info,
        order_clamped=sorted(ren.order_clamped), peak_limit=ren.peak,
    )
