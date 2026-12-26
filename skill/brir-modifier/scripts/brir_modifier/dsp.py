"""여러 모듈이 함께 쓰는 기초 DSP. 패키지의 다른 모듈을 import하지 않는다."""
from __future__ import annotations

import functools
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numpy.lib.stride_tricks import as_strided
from scipy import fft as sfft
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfilt, sosfilt_zi, sosfiltfilt

try:  # sosfilt의 계산 커널. 호출당 인자 검사 비용을 건너뛴다(없으면 공개 API를 쓴다)
    from scipy.signal._sosfilt import _sosfilt
except ImportError:  # pragma: no cover
    _sosfilt = None

FS, N = 48000, 98646


def ms(v, fs=FS):
    return int(round(v * fs / 1000))


def db(p):
    return float(10 * np.log10(max(float(p), 1e-30)))


def lin(d):
    return 10 ** (d / 10)


def onset(ir):
    """피크의 10%에 처음 닿는 샘플. 1차원 배열 전용."""
    assert ir.ndim == 1
    p = np.abs(ir)
    return int(np.argmax(p >= p.max() * 0.1))


def itd_from_filtered(y, fs, nfft):
    """이미 대역을 거른 (n, 2) 신호의 ITD(us). 양수면 왼쪽 귀가 늦다. 탐색 범위는 ±1ms."""
    r = np.fft.irfft(np.fft.rfft(y[:, 0], nfft) * np.conj(np.fft.rfft(y[:, 1], nfft)), nfft)
    lag = int(round(fs / 1000))
    v = np.r_[r[-lag:], r[:lag + 1]]
    i = int(np.clip(np.argmax(v), 1, len(v) - 2))
    a, b, c = v[i - 1], v[i], v[i + 1]
    frac = 0.5 * (a - c) / (a - 2 * b + c + 1e-30)
    return float((i - lag + frac) / fs * 1e6)


@functools.lru_cache(maxsize=64)
def bp_sos(lo, hi, fs=FS, order=4):
    """Butterworth 대역통과 SOS. 캐시된 배열이므로 고치지 말 것."""
    return butter(order, [lo, hi], "bandpass", fs=fs, output="sos")


@functools.lru_cache(maxsize=64)
def bp_zi(lo, hi, fs=FS, order=4):
    return sosfilt_zi(bp_sos(lo, hi, fs, order))


def _along(x, s, axis):
    index = [slice(None)] * x.ndim
    index[axis] = s
    return x[tuple(index)]


def fast_sosfiltfilt(sos, x, zi=None, axis=0):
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
    zi = sosfilt_zi(sos) if zi is None else zi
    if (_sosfilt is not None and x.dtype == np.float64 and sos.dtype == np.float64
            and (x.ndim == 1 or (x.ndim == 2 and axis == 0))):
        return _filtfilt_kernel(sos, x, zi, edge)
    ext = np.concatenate((2 * _along(x, slice(0, 1), axis) - _along(x, slice(edge, 0, -1), axis),
                          x,
                          2 * _along(x, slice(-1, None), axis) - _along(x, slice(-2, -(edge + 2), -1), axis)),
                         axis=axis)
    shape = [1] * x.ndim
    shape[axis] = 2
    zi = zi.reshape([n_sections] + shape)
    y = sosfilt(sos, ext, axis=axis, zi=zi * _along(ext, slice(0, 1), axis))[0]
    y_0 = _along(y, slice(-1, None), axis)
    y = sosfilt(sos, _along(y, slice(None, None, -1), axis), axis=axis, zi=zi * y_0)[0]
    return _along(_along(y, slice(None, None, -1), axis), slice(edge, -edge), axis)


def _filtfilt_kernel(sos, x, zi, edge):
    """fast_sosfiltfilt의 float64 1차원 / (n, 열) 경로. 열마다 연속인 버퍼에서 커널을 직접 부른다."""
    cols = x[None] if x.ndim == 1 else x.T
    m, n = cols.shape
    ext = np.empty((m, n + 2 * edge))
    ext[:, :edge] = 2 * cols[:, :1] - cols[:, edge:0:-1]
    ext[:, edge:edge + n] = cols
    ext[:, edge + n:] = 2 * cols[:, -1:] - cols[:, -2:-(edge + 2):-1]
    _sosfilt(sos, ext, zi[None] * ext[:, 0, None, None])
    back = np.ascontiguousarray(ext[:, ::-1])
    _sosfilt(sos, back, zi[None] * back[:, 0, None, None])
    y = back[:, ::-1][:, edge:-edge]
    return y[0] if x.ndim == 1 else y.T


def _bandpassed(x, lo, hi, fs):
    return fast_sosfiltfilt(bp_sos(lo, hi, fs), x, bp_zi(lo, hi, fs))


def _flatten_gain(r, beta, fs):
    """1ms 에너지의 요동을 줄이는 두 귀 공통 이득 (n, 1)."""
    p = uniform_filter1d(_bandpassed(r, 500, 4000, fs) ** 2, ms(1, fs), axis=0, mode="constant").max(axis=1)
    ref = uniform_filter1d(p, ms(8, fs), mode="constant")
    eps = p.max() * 1e-6 + 1e-30
    g = np.clip(((ref + eps) / (p + eps)) ** (beta / 2), 0.4, 1.6)
    return uniform_filter1d(g, ms(0.5, fs))[:, None]


def density_flatten(sig, t0, win_level_a, win_level_b, flatten_beta, fs=FS):
    """4ms 밀도 평탄화 뒤 1ms 평탄화. 반환: (평탄화한 신호, 4ms 이득 (n, 1)).

    기준 레벨은 t0+[win_level_a, win_level_b] ms의 500Hz~2kHz 4ms 에너지 중앙값이다.
    """
    e_mid = uniform_filter1d(np.mean(_bandpassed(sig, 500, 2000, fs) ** 2, axis=1), ms(4, fs), mode="constant")
    level = float(np.median(e_mid[t0 + ms(win_level_a, fs):t0 + ms(win_level_b, fs)]))
    g_env = np.clip(np.sqrt((level + 1e-30) / (e_mid + level * 1e-3 + 1e-30)), 0.15, 3.5)
    g_env = uniform_filter1d(g_env, ms(3, fs), mode="nearest")[:, None]
    g_flat = _flatten_gain(sig * g_env, flatten_beta, fs)
    return sig * g_env * g_flat, g_env


# ---------------------------------------------------------------- 스레드 병렬
class Pool:
    """순서를 지키는 스레드 map. workers가 1이면 같은 계산을 직렬로 실행해 결과가 동일하다.

    작업 함수 안에서 다시 map을 부르지 말 것(교착).
    """

    def __init__(self, workers):
        self._executor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None

    def map(self, fn, *iterables):
        if self._executor is None:
            return list(map(fn, *iterables))
        return list(self._executor.map(fn, *iterables))

    def close(self):
        if self._executor is not None:
            self._executor.shutdown(cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---------------------------------------------------------------- 원형 STFT와 위상차 워핑
def stft_circular(s, window, hop):
    """s: (2, P) float32, P는 hop의 배수. 주기 신호의 STFT (2, 프레임, 빈). 창 길이는 4 * hop."""
    count = s.shape[1] // hop
    ext = np.concatenate([s, s[:, :3 * hop]], axis=1)  # 마지막 프레임들이 앞으로 감기는 부분
    view = as_strided(ext, (2, count, 4 * hop), (ext.strides[0], hop * ext.strides[1], ext.strides[1]),
                      writeable=False)
    return sfft.rfft(view * window, overwrite_x=True)


def istft_circular(Z, window, hop):
    """stft_circular의 역변환. 75% 겹침 주기 Hann의 창 제곱합은 1.5다. 반환: (2, P) float32."""
    frames = sfft.irfft(Z, 4 * hop)
    frames *= window
    count = frames.shape[1]
    out = frames[:, :, :hop].copy()
    for j in range(1, 4):
        part = frames[:, :, j * hop:(j + 1) * hop]
        out[:, j:] += part[:, :count - j]
        out[:, :j] += part[:, count - j:]
    out *= np.float32(1.0 / 1.5)
    return out.reshape(2, -1)


def warp_plan(bins, frames, n_bins, max_samples):
    """warp_phase가 거듭 쓰는 색인. bins는 비지 않은 대역의 (시작, 끝) 빈, Z의 한 귀는 (frames, n_bins)다.

    반환: (표본의 평탄 색인, 표본의 대역, 대역별 시작, 대역별 표본 수, 대역에 속한 빈, 그 빈의 대역).
    """
    row = np.arange(frames)[:, None] * n_bins
    samples, bin_ids = [], []
    for i0, i1 in bins:
        flat = (row + np.arange(i0, i1)).ravel()
        samples.append(flat[::max(1, -(-flat.size // max_samples))])
        bin_ids.append(np.arange(i0, i1))
    count = np.array([len(v) for v in samples])
    band = np.arange(len(bins))
    return (np.concatenate(samples), np.repeat(band, count), np.cumsum(count) - count, count.astype(np.float32),
            np.concatenate(bin_ids), np.repeat(band, [len(v) for v in bin_ids]))


def solve_mobius(samples, band, starts, count, ic):
    """대역별 mean((c + B) / (1 + B*c)) == ic인 B(float32).

    samples는 대역을 이어 붙인 c(float32), band는 표본의 대역, starts는 대역 시작 위치, count는 대역별 표본 수다.
    평균은 B에 대해 단조 증가한다. 뉴턴 3회이며 구간을 벗어나면 이분한다.
    """
    ic = np.asarray(ic, np.float32)
    lo, hi = np.full(len(starts), -0.999, np.float32), np.full(len(starts), 0.999, np.float32)
    b = np.clip(2 * ic / (1 + ic ** 2), lo, hi)
    one_minus = samples * samples
    np.subtract(1.0, one_minus, out=one_minus)
    bx, q = np.empty_like(samples), np.empty_like(samples)
    for _ in range(3):
        b.take(band, out=bx, mode="clip")
        np.multiply(bx, samples, out=q)
        q += 1.0
        np.reciprocal(q, out=q)
        bx += samples
        bx *= q
        value = np.add.reduceat(bx, starts) / count - ic
        q *= q
        q *= one_minus
        slope = np.add.reduceat(q, starts) / count
        lo = np.where(value < 0, b, lo)
        hi = np.where(value > 0, b, hi)
        step = b - value / np.maximum(slope, 1e-12)
        b = np.where((step >= lo) & (step <= hi), step, 0.5 * (lo + hi))
    return b


def warp_phase(Z, mag_lr, plan, ic_cmd):
    """Z(2, 프레임, 빈) complex64의 크기를 목표로 바꾸고, 대역별 귀간 위상차를 Möbius 변환으로 옮긴다(제자리).

    mag_lr은 귀별 목표 크기 (2, 1, 빈) float32다. 평균 위상은 보존한다. |Z| == 0인 셀은 위상 (1, 0)으로 둔다.
    plan은 warp_plan()의 반환값이다.
    """
    sample_ids, band, starts, count, bin_ids, bin_band = plan
    mag = np.abs(Z)  # 아래에서 Z를 제자리에서 단위 위상자로 바꾼다
    zero = None
    if not mag.all():
        zero = mag == 0
        mag[zero] = 1
    Z *= np.reciprocal(mag, out=mag)
    if zero is not None:
        Z[zero] = 1
    x = np.conj(Z[1])
    x *= Z[0]
    c, s = x.real, x.imag

    samples = c.ravel().take(sample_ids, mode="clip")
    np.clip(samples, -1.0, 1.0, out=samples)
    b = solve_mobius(samples, band, starts, count, ic_cmd)

    k = np.ones(Z.shape[2], np.float32)
    k[bin_ids] = np.sqrt((1 - b) / (1 + b))[bin_band]
    rot = np.empty_like(x)
    nr, ni = rot.real, rot.imag
    np.multiply(c, 1 - k, out=nr)
    nr += 1 + k
    np.multiply(s, k - 1, out=ni)
    norm = nr * nr
    norm += ni * ni
    np.sqrt(norm, out=norm)
    nr /= norm
    ni /= norm
    Z[0] *= rot
    Z[1] *= np.conj(rot, out=rot)
    Z *= mag_lr
    return Z
