"""六麦平面远场阵列，ch0 指向 0°，从阵列上方看按逆时针编号。

输入形状为 (采样点, 6)，或 ReSpeaker 原始 (采样点, 8)，末两路是回放参考。
支持 int16 PCM 或 [-1, 1] 浮点波形。方向是声源所在方位，单位为度。
"""

import numpy as np


RADIUS_M = 0.0463
SOUND_SPEED_M_S = 343.0
MIC_ANGLES = np.deg2rad(np.arange(6) * 60.0)


def _microphones(pcm, sr):
    samples = np.asarray(pcm)
    if not isinstance(sr, (int, np.integer)) or sr <= 0:
        raise ValueError("sample rate must be a positive integer")
    if samples.ndim != 2 or samples.shape[1] not in (6, 8) or len(samples) == 0:
        raise ValueError("expected a nonempty (samples, 6 or 8) recording")
    samples = samples[:, :6]
    if samples.dtype == np.int16:
        return samples.astype(np.float64) / 32768.0
    if samples.dtype.kind != "f" or not np.isfinite(samples).all() or np.max(np.abs(samples)) > 1:
        raise ValueError("expected int16 PCM or normalized finite float samples")
    return samples


def _arrival_times(angles_deg):
    # The microphone closest to a far-field source receives its wave first.
    return -RADIUS_M * np.cos(np.deg2rad(angles_deg)[..., None] - MIC_ANGLES) / SOUND_SPEED_M_S


def estimate_doa_gcc_phat(pcm_6ch: np.ndarray, sr: int = 16000) -> float:
    """Steer all 15 GCC-PHAT microphone pairs over a 2° azimuth grid."""
    samples = _microphones(pcm_6ch, sr)
    if len(samples) < 16:
        raise ValueError("direction estimation requires at least 16 samples")
    width = min(len(samples), max(16, round(0.032 * sr)))
    nfft = 1 << (2 * width - 1).bit_length()
    left, right = np.triu_indices(6, k=1)
    cross = np.zeros((nfft // 2 + 1, len(left)), dtype=np.complex128)
    window = np.hanning(width)[:, None]
    for start in range(0, len(samples) - width + 1, max(1, width // 2)):
        frame = samples[start:start + width]
        spectrum = np.fft.rfft((frame - frame.mean(axis=0)) * window, n=nfft, axis=0)
        cross += spectrum[:, left] * spectrum[:, right].conj()

    # Limit PHAT to the speech band. A relative floor leaves silent bins silent.
    frequencies = np.fft.rfftfreq(nfft, d=1 / sr)
    cross[(frequencies < 200) | (frequencies > 4000)] = 0
    magnitude = np.abs(cross)
    valid = magnitude > magnitude.max(axis=0) * 1e-8
    phat = np.divide(cross, magnitude, out=np.zeros_like(cross), where=valid)
    oversample = 8
    gcc = np.fft.irfft(phat, n=nfft * oversample, axis=0)
    angles = np.arange(0.0, 360.0, 2.0)
    arrival = _arrival_times(angles)
    lag = (arrival[:, left] - arrival[:, right]) * sr * oversample
    lower = np.floor(lag).astype(int)
    fraction = lag - lower
    pair = np.arange(len(left))
    scores = ((1 - fraction) * gcc[lower, pair] + fraction * gcc[lower + 1, pair]).sum(axis=1)
    if not np.any(valid) or np.allclose(samples, samples[:, :1], rtol=0, atol=1e-12) or np.ptp(scores) < 1e-12:
        raise ValueError("no usable directional signal in the selected audio")
    return float(angles[np.argmax(scores)])


def delay_and_sum(pcm_6ch: np.ndarray, angle_deg: float, sr: int = 16000) -> np.ndarray:
    """Advance each channel by its fractional arrival time, returning mono int16 PCM."""
    samples = _microphones(pcm_6ch, sr)
    if not np.isscalar(angle_deg) or not np.isfinite(angle_deg):
        raise ValueError("angle must be finite")
    delays = _arrival_times(float(angle_deg))
    # Zero guards between the ends prevent circular shifts into the opposite edge.
    guard = 64 + int(np.ceil(sr * RADIUS_M / SOUND_SPEED_M_S))
    nfft = 1 << (len(samples) + 2 * guard - 1).bit_length()
    angular_frequency = 2 * np.pi * np.fft.rfftfreq(nfft, d=1 / sr)
    aligned = np.zeros(len(angular_frequency), dtype=np.complex128)
    for channel, delay in enumerate(delays):
        spectrum = np.fft.rfft(samples[:, channel], n=nfft)
        aligned += spectrum * np.exp(1j * angular_frequency * delay)
    mono = np.fft.irfft(aligned / len(delays), n=nfft)[:len(samples)]
    return np.clip(np.rint(mono * 32768), -32768, 32767).astype(np.int16)
