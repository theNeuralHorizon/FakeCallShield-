"""
features.py
─────────────────────────────────────────────────────────────────────────────
Extracts discriminative features for real vs. AI voice classification.

Feature groups (all computed from-scratch, no librosa):
  1. MFCC (13) + Delta (13) + Delta-Delta (13) = 39 per frame
  2. Spectral: centroid, spread, flux, rolloff, ZCR, RMS = 6 per frame
  3. Pitch jitter: RAP, ppq5, local jitter = 3 per signal
  4. Shimmer: apq3, apq5, local shimmer = 3 per signal
  5. Harmonic-to-noise ratio (HNR) = 1 per signal
  6. F0 contour stats: range, std, rate-of-change mean/std = 4 per signal
  7. Phase continuity: mean/std of inter-frame phase diff = 2 per signal
  8. Spectral envelope smoothness = 1 per signal

Frame-level features (groups 1-2): aggregated via mean+std = (39+6)*2 = 90
Signal-level features (groups 3-8): 3+3+1+4+2+1 = 14

Total: 90 + 14 = 104 features per sample.
"""

import os
import logging
import argparse
import numpy as np
import pickle
from scipy.fftpack import dct
from scipy.signal import get_window

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

SAMPLE_RATE  = 16000
N_MFCC       = 13
N_MELS       = 40
N_FFT        = 512
HOP_LENGTH   = 160
WIN_LENGTH   = 400
F_MIN        = 20.0
F_MAX        = 8000.0
PRE_EMPH     = 0.97

# Feature names for interpretability (used by inference to generate reasons)
FEATURE_NAMES = []


def _build_feature_names():
    """Build human-readable names for all 104 features."""
    global FEATURE_NAMES
    names = []
    for prefix in ["mfcc", "delta", "delta2"]:
        for i in range(N_MFCC):
            names.append(f"{prefix}_{i}_mean")
            names.append(f"{prefix}_{i}_std")
    # Wait — we aggregate differently. Let me fix:
    # Aggregation is: [mean_of_all_dims, std_of_all_dims] per feature group
    names = []
    # MFCC mean (13) + MFCC std (13)
    for i in range(N_MFCC): names.append(f"mfcc_{i}_mean")
    for i in range(N_MFCC): names.append(f"mfcc_{i}_std")
    # Delta mean (13) + Delta std (13)
    for i in range(N_MFCC): names.append(f"delta_{i}_mean")
    for i in range(N_MFCC): names.append(f"delta_{i}_std")
    # Delta2 mean (13) + Delta2 std (13)
    for i in range(N_MFCC): names.append(f"delta2_{i}_mean")
    for i in range(N_MFCC): names.append(f"delta2_{i}_std")
    # Spectral mean (6) + Spectral std (6)
    for feat in ["centroid", "spread", "flux", "rolloff", "zcr", "rms"]:
        names.append(f"spec_{feat}_mean")
    for feat in ["centroid", "spread", "flux", "rolloff", "zcr", "rms"]:
        names.append(f"spec_{feat}_std")
    # Signal-level features
    names.extend(["jitter_local", "jitter_rap", "jitter_ppq5"])
    names.extend(["shimmer_local", "shimmer_apq3", "shimmer_apq5"])
    names.append("hnr")
    names.extend(["f0_range", "f0_std", "f0_delta_mean", "f0_delta_std"])
    names.extend(["phase_continuity_mean", "phase_continuity_std"])
    names.append("spectral_envelope_smoothness")
    # New features (50 total)
    for i in range(20):
        names.append(f"cqcc_{i}_mean")
    for i in range(20):
        names.append(f"cqcc_{i}_std")
    names.extend(["group_delay_mean", "group_delay_std", "group_delay_range", "group_delay_kurtosis"])
    names.extend(["mod_spec_peak_band0", "mod_spec_energy_band0",
                   "mod_spec_peak_band1", "mod_spec_energy_band1",
                   "mod_spec_peak_band2", "mod_spec_energy_band2"])
    FEATURE_NAMES = names
    return names

_build_feature_names()


# ── Mel filter bank ──────────────────────────────────────────────────────

def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)

def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

def mel_filterbank(n_mels, n_fft, sr, f_min, f_max):
    mel_min = hz_to_mel(f_min)
    mel_max = hz_to_mel(f_max)
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts  = mel_to_hz(mel_pts)
    bin_pts = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    fbank = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        lo, center, hi = bin_pts[m-1], bin_pts[m], bin_pts[m+1]
        for k in range(lo, center):
            if center != lo:
                fbank[m-1, k] = (k - lo) / (center - lo)
        for k in range(center, hi):
            if hi != center:
                fbank[m-1, k] = (hi - k) / (hi - center)
    return fbank


def pre_emphasis(signal, coeff=PRE_EMPH):
    return np.append(signal[0], signal[1:] - coeff * signal[:-1])


def frame_signal(signal, frame_len, hop):
    n = len(signal)
    n_frames = 1 + (n - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + np.arange(n_frames)[:, None] * hop
    return signal[idx]


# ── MFCC ─────────────────────────────────────────────────────────────────

def extract_mfcc(signal, sr=SAMPLE_RATE):
    sig = pre_emphasis(signal)
    frames = frame_signal(sig, WIN_LENGTH, HOP_LENGTH)
    window = get_window("hamming", WIN_LENGTH)
    frames = frames * window[None, :]
    mag = np.abs(np.fft.rfft(frames, n=N_FFT))
    power = (1.0 / N_FFT) * (mag ** 2)
    fbank = mel_filterbank(N_MELS, N_FFT, sr, F_MIN, F_MAX)
    mel_e = np.dot(power, fbank.T)
    mel_e = np.where(mel_e > 0, mel_e, 1e-10)
    log_mel = np.log(mel_e)
    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, :N_MFCC]
    return mfcc


def compute_delta(feat, width=2):
    n_frames, n_feat = feat.shape
    delta = np.zeros_like(feat)
    padded = np.pad(feat, ((width, width), (0, 0)), mode="edge")
    for t in range(n_frames):
        numer = sum(n * padded[t + width + n] for n in range(-width, width + 1))
        denom = 2 * sum(n * n for n in range(1, width + 1))
        delta[t] = numer / (denom + 1e-9)
    return delta


# ── Spectral features ────────────────────────────────────────────────────

def spectral_features(signal, sr=SAMPLE_RATE):
    sig = pre_emphasis(signal)
    frames = frame_signal(sig, WIN_LENGTH, HOP_LENGTH)
    window = get_window("hamming", WIN_LENGTH)
    frames = frames * window[None, :]
    mag = np.abs(np.fft.rfft(frames, n=N_FFT))
    power = mag ** 2
    freqs = np.fft.rfftfreq(N_FFT, d=1.0/sr)

    total = power.sum(axis=1, keepdims=True) + 1e-10
    centroid = (power * freqs[None, :]).sum(axis=1) / total[:, 0]
    spread = np.sqrt(((power * (freqs[None, :] - centroid[:, None])**2).sum(axis=1)) / total[:, 0])
    diff_power = np.diff(power, axis=0, prepend=power[:1])
    flux = np.sqrt((diff_power ** 2).sum(axis=1))
    cumsum = np.cumsum(power, axis=1)
    rolloff = np.array([freqs[np.searchsorted(cumsum[i], 0.85 * cumsum[i, -1])] for i in range(len(frames))])
    signs = np.sign(frames)
    zcr = (np.abs(np.diff(signs, axis=1)) > 0).mean(axis=1)
    rms = np.sqrt((frames ** 2).mean(axis=1))

    return np.stack([centroid, spread, flux, rolloff, zcr, rms], axis=1)


# ── NEW: Pitch analysis (F0 + jitter) ───────────────────────────────────

def estimate_f0_autocorrelation(signal, sr=SAMPLE_RATE, frame_len=800, hop=400):
    """Estimate F0 per frame using autocorrelation method."""
    min_lag = int(sr / 500)   # max F0 = 500 Hz
    max_lag = int(sr / 60)    # min F0 = 60 Hz
    n_frames = (len(signal) - frame_len) // hop + 1
    f0s = []
    voiced_mask = []

    for i in range(n_frames):
        start = i * hop
        frame = signal[start:start + frame_len]
        frame = frame - frame.mean()

        # Autocorrelation
        corr = np.correlate(frame, frame, mode='full')
        corr = corr[len(corr)//2:]  # positive lags only

        if corr[0] < 1e-10:
            f0s.append(0)
            voiced_mask.append(False)
            continue

        corr = corr / corr[0]  # normalize

        # Find peak in valid lag range
        search_region = corr[min_lag:min(max_lag, len(corr))]
        if len(search_region) == 0:
            f0s.append(0)
            voiced_mask.append(False)
            continue

        peak_idx = np.argmax(search_region) + min_lag
        peak_val = corr[peak_idx]

        if peak_val > 0.3:  # voiced threshold
            f0 = sr / peak_idx
            f0s.append(f0)
            voiced_mask.append(True)
        else:
            f0s.append(0)
            voiced_mask.append(False)

    return np.array(f0s), np.array(voiced_mask)


def compute_jitter(f0s, voiced):
    """Compute jitter measures from F0 contour (voiced frames only)."""
    voiced_f0 = f0s[voiced]
    if len(voiced_f0) < 5:
        return 0.0, 0.0, 0.0

    periods = 1.0 / (voiced_f0 + 1e-10)

    # Local jitter: average absolute period-to-period difference / mean period
    diffs = np.abs(np.diff(periods))
    local_jitter = np.mean(diffs) / (np.mean(periods) + 1e-10)

    # RAP (Relative Average Perturbation): 3-point running average
    if len(periods) >= 3:
        running_avg = np.convolve(periods, np.ones(3)/3, mode='valid')
        rap = np.mean(np.abs(periods[1:len(running_avg)+1] - running_avg)) / (np.mean(periods) + 1e-10)
    else:
        rap = local_jitter

    # ppq5 (5-point Period Perturbation Quotient)
    if len(periods) >= 5:
        running_avg5 = np.convolve(periods, np.ones(5)/5, mode='valid')
        ppq5 = np.mean(np.abs(periods[2:len(running_avg5)+2] - running_avg5)) / (np.mean(periods) + 1e-10)
    else:
        ppq5 = local_jitter

    return local_jitter, rap, ppq5


def compute_shimmer(signal, f0s, voiced, sr=SAMPLE_RATE):
    """Compute shimmer from amplitude of voiced periods."""
    voiced_f0 = f0s[voiced]
    if len(voiced_f0) < 5:
        return 0.0, 0.0, 0.0

    # Extract peak amplitudes per period
    amplitudes = []
    pos = 0
    for f0 in voiced_f0:
        period = int(sr / (f0 + 1e-10))
        period = max(period, 8)
        end = min(pos + period, len(signal))
        if end > pos:
            amplitudes.append(np.max(np.abs(signal[pos:end])))
        pos += period
        if pos >= len(signal):
            break

    amplitudes = np.array(amplitudes)
    if len(amplitudes) < 3:
        return 0.0, 0.0, 0.0

    # Local shimmer
    diffs = np.abs(np.diff(amplitudes))
    local_shimmer = np.mean(diffs) / (np.mean(amplitudes) + 1e-10)

    # apq3
    if len(amplitudes) >= 3:
        running_avg3 = np.convolve(amplitudes, np.ones(3)/3, mode='valid')
        apq3 = np.mean(np.abs(amplitudes[1:len(running_avg3)+1] - running_avg3)) / (np.mean(amplitudes) + 1e-10)
    else:
        apq3 = local_shimmer

    # apq5
    if len(amplitudes) >= 5:
        running_avg5 = np.convolve(amplitudes, np.ones(5)/5, mode='valid')
        apq5 = np.mean(np.abs(amplitudes[2:len(running_avg5)+2] - running_avg5)) / (np.mean(amplitudes) + 1e-10)
    else:
        apq5 = local_shimmer

    return local_shimmer, apq3, apq5


def compute_hnr(signal, f0s, voiced, sr=SAMPLE_RATE):
    """Harmonic-to-Noise Ratio via autocorrelation."""
    voiced_f0 = f0s[voiced]
    if len(voiced_f0) == 0:
        return 0.0

    median_f0 = np.median(voiced_f0)
    period = int(sr / (median_f0 + 1e-10))

    # Use middle of signal for HNR estimate
    mid = len(signal) // 2
    frame = signal[max(0, mid - period * 3):min(len(signal), mid + period * 3)]
    if len(frame) < period * 2:
        return 0.0

    frame = frame - frame.mean()
    corr = np.correlate(frame, frame, mode='full')
    corr = corr[len(corr)//2:]

    if corr[0] < 1e-10:
        return 0.0

    r0 = corr[0]
    r_period = corr[min(period, len(corr)-1)] if period < len(corr) else 0

    if r0 - r_period <= 0:
        return 40.0  # very high HNR (mostly harmonic)

    ratio = r_period / (r0 - r_period + 1e-10)
    if ratio <= 0:
        return -10.0
    hnr = 10 * np.log10(max(ratio, 1e-10))
    return float(np.clip(hnr, -10, 40))


def compute_f0_contour_stats(f0s, voiced):
    """Statistics of the F0 contour for prosody analysis."""
    voiced_f0 = f0s[voiced]
    if len(voiced_f0) < 3:
        return 0.0, 0.0, 0.0, 0.0

    f0_range = (np.max(voiced_f0) - np.min(voiced_f0)) / (np.mean(voiced_f0) + 1e-10)
    f0_std = np.std(voiced_f0) / (np.mean(voiced_f0) + 1e-10)
    f0_delta = np.diff(voiced_f0)
    f0_delta_mean = np.mean(np.abs(f0_delta)) / (np.mean(voiced_f0) + 1e-10)
    f0_delta_std = np.std(f0_delta) / (np.mean(voiced_f0) + 1e-10)

    return f0_range, f0_std, f0_delta_mean, f0_delta_std


def compute_phase_continuity(signal):
    """Measure phase continuity across STFT frames (vocoders disrupt this)."""
    sig = pre_emphasis(signal)
    frames = frame_signal(sig, WIN_LENGTH, HOP_LENGTH)
    window = get_window("hamming", WIN_LENGTH)
    frames = frames * window[None, :]

    stft = np.fft.rfft(frames, n=N_FFT)
    phase = np.angle(stft)

    # Inter-frame phase difference
    phase_diff = np.diff(phase, axis=0)
    # Wrap to [-pi, pi]
    phase_diff = np.arctan2(np.sin(phase_diff), np.cos(phase_diff))

    # Phase continuity = how consistent the phase progression is
    phase_diff_var = np.var(phase_diff, axis=0)  # per-bin variance
    return np.mean(phase_diff_var), np.std(phase_diff_var)


def compute_spectral_envelope_smoothness(signal):
    """How smooth the spectral envelope is (TTS tends to be smoother)."""
    sig = pre_emphasis(signal)
    frames = frame_signal(sig, WIN_LENGTH, HOP_LENGTH)
    window = get_window("hamming", WIN_LENGTH)
    frames = frames * window[None, :]
    mag = np.abs(np.fft.rfft(frames, n=N_FFT))

    # Average spectrum
    avg_spectrum = np.mean(mag, axis=0)
    # Smoothness = inverse of spectral derivative variance
    spectral_diff = np.diff(avg_spectrum)
    smoothness = 1.0 / (np.var(spectral_diff) + 1e-10)
    return np.log10(smoothness + 1e-10)


# ── NEW: Constant-Q Cepstral Coefficients (CQCC) ────────────────────────

def compute_cqcc(signal, sr=SAMPLE_RATE, n_cqcc=20, bins_per_octave=12):
    """
    Compute CQCC (Constant-Q Cepstral Coefficients).
    CQCCs use log-frequency resolution, better at capturing pitch harmonics
    and vocoder artifacts than standard MFCCs.

    Returns (n_frames, n_cqcc) matrix.
    """
    sig = pre_emphasis(signal)
    f_min = 15.0
    n_octaves = int(np.floor(np.log2(sr / 2 / f_min)))
    n_bins = n_octaves * bins_per_octave

    # Compute CQ frequencies
    cq_freqs = f_min * (2.0 ** (np.arange(n_bins) / bins_per_octave))
    cq_freqs = cq_freqs[cq_freqs < sr / 2]  # clip to Nyquist
    n_bins = len(cq_freqs)

    # Frame the signal
    frames = frame_signal(sig, WIN_LENGTH, HOP_LENGTH)
    window = get_window("hamming", WIN_LENGTH)
    frames = frames * window[None, :]

    # FFT
    mag = np.abs(np.fft.rfft(frames, n=N_FFT))
    fft_freqs = np.fft.rfftfreq(N_FFT, d=1.0 / sr)

    # Map FFT bins to CQ bins using triangular filters
    cq_spec = np.zeros((len(frames), n_bins), dtype=np.float64)
    for b in range(n_bins):
        center = cq_freqs[b]
        # Q factor: constant ratio of center freq to bandwidth
        q = 1.0 / (2.0 ** (1.0 / bins_per_octave) - 1.0)
        bw = center / q
        low = center - bw / 2
        high = center + bw / 2

        # Triangular filter
        for k, f in enumerate(fft_freqs):
            if low <= f <= center:
                w = (f - low) / (center - low + 1e-10)
                cq_spec[:, b] += mag[:, k] * w
            elif center < f <= high:
                w = (high - f) / (high - center + 1e-10)
                cq_spec[:, b] += mag[:, k] * w

    # Log compression
    cq_spec = np.log(cq_spec + 1e-10)

    # DCT to get cepstral coefficients
    from scipy.fft import dct
    cqcc = dct(cq_spec, type=2, axis=1, norm='ortho')[:, :n_cqcc]

    return cqcc


# ── NEW: Group Delay Features ────────────────────────────────────────────

def compute_group_delay(signal, sr=SAMPLE_RATE):
    """
    Compute modified group delay function.
    Group delay = derivative of phase spectrum.
    Vocoders introduce phase discontinuities that group delay exposes.

    Returns (mean, std, range, kurtosis) of group delay.
    """
    sig = pre_emphasis(signal)
    frames = frame_signal(sig, WIN_LENGTH, HOP_LENGTH)
    window = get_window("hamming", WIN_LENGTH)
    frames_w = frames * window[None, :]

    # Also compute n*x[n] for group delay
    n_weights = np.arange(WIN_LENGTH, dtype=np.float64)
    frames_nw = frames * (n_weights[None, :] * window[None, :])

    X = np.fft.rfft(frames_w, n=N_FFT)
    Y = np.fft.rfft(frames_nw, n=N_FFT)

    # Group delay: Re(Y * conj(X)) / |X|^2
    power = np.abs(X) ** 2 + 1e-10
    gd = np.real(Y * np.conj(X)) / power

    # Aggregate across frames and frequency bins
    gd_flat = gd.flatten()
    # Remove extreme outliers (clip to 3 sigma)
    mu = np.mean(gd_flat)
    sigma = np.std(gd_flat) + 1e-10
    gd_clipped = gd_flat[np.abs(gd_flat - mu) < 3 * sigma]

    if len(gd_clipped) < 10:
        gd_clipped = gd_flat

    gd_mean = np.mean(gd_clipped)
    gd_std = np.std(gd_clipped)
    gd_range = np.ptp(gd_clipped)

    # Kurtosis (excess)
    if gd_std > 1e-10:
        gd_kurtosis = np.mean(((gd_clipped - gd_mean) / gd_std) ** 4) - 3.0
    else:
        gd_kurtosis = 0.0

    return np.array([gd_mean, gd_std, gd_range, gd_kurtosis], dtype=np.float64)


# ── NEW: Modulation Spectrum Features ────────────────────────────────────

def compute_modulation_spectrum(signal, sr=SAMPLE_RATE):
    """
    Compute modulation spectrum in 3 sub-bands.
    Human speech has characteristic ~4Hz syllabic modulation that TTS
    often gets wrong (too regular or wrong rate).

    Sub-bands: 0-1kHz (low), 1-4kHz (mid), 4-8kHz (high)
    Per band: peak modulation frequency + energy in 2-8Hz

    Returns 6-element array.
    """
    from scipy.signal import butter, sosfilt, hilbert

    features = []
    bands = [(80, 1000), (1000, 4000), (4000, min(7999, sr // 2 - 1))]
    nyq = sr / 2

    for low_hz, high_hz in bands:
        low = low_hz / nyq
        high = min(high_hz / nyq, 0.99)

        if low >= high or low <= 0:
            features.extend([0.0, 0.0])
            continue

        try:
            sos = butter(4, [low, high], btype='bandpass', output='sos')
            filtered = sosfilt(sos, signal).astype(np.float64)

            # Compute temporal envelope via Hilbert transform
            analytic = hilbert(filtered)
            envelope = np.abs(analytic)

            # Remove DC from envelope
            envelope -= np.mean(envelope)

            # FFT of envelope to get modulation spectrum
            mod_fft = np.abs(np.fft.rfft(envelope))
            mod_freqs = np.fft.rfftfreq(len(envelope), d=1.0 / sr)

            # Find peak modulation frequency (in 1-20 Hz range — speech modulation)
            mod_mask = (mod_freqs >= 1.0) & (mod_freqs <= 20.0)
            if np.any(mod_mask):
                mod_spectrum = mod_fft[mod_mask]
                mod_freq_range = mod_freqs[mod_mask]
                peak_idx = np.argmax(mod_spectrum)
                peak_freq = mod_freq_range[peak_idx]
            else:
                peak_freq = 0.0

            # Energy in 2-8 Hz band (syllabic rate)
            syllabic_mask = (mod_freqs >= 2.0) & (mod_freqs <= 8.0)
            if np.any(syllabic_mask):
                syllabic_energy = np.mean(mod_fft[syllabic_mask] ** 2)
                syllabic_energy = np.log10(syllabic_energy + 1e-10)
            else:
                syllabic_energy = -10.0

            features.extend([peak_freq, syllabic_energy])

        except Exception:
            features.extend([0.0, 0.0])

    return np.array(features, dtype=np.float64)


# ── Full feature pipeline ────────────────────────────────────────────────

def extract_features_from_signal(signal):
    """
    Full feature vector for one signal.
    Returns 1-D array of shape (154,).
    104 original + 40 CQCC + 4 group delay + 6 modulation = 154
    """
    # Frame-level features (aggregated to mean+std)
    mfcc = extract_mfcc(signal)
    delta = compute_delta(mfcc)
    delta2 = compute_delta(delta)
    spec = spectral_features(signal)

    def agg(x):
        return np.concatenate([x.mean(axis=0), x.std(axis=0)])

    frame_features = np.concatenate([agg(mfcc), agg(delta), agg(delta2), agg(spec)])

    # Signal-level features
    f0s, voiced = estimate_f0_autocorrelation(signal)

    jitter_local, jitter_rap, jitter_ppq5 = compute_jitter(f0s, voiced)
    shimmer_local, shimmer_apq3, shimmer_apq5 = compute_shimmer(signal, f0s, voiced)
    hnr = compute_hnr(signal, f0s, voiced)
    f0_range, f0_std, f0_delta_mean, f0_delta_std = compute_f0_contour_stats(f0s, voiced)
    phase_mean, phase_std = compute_phase_continuity(signal)
    spec_smoothness = compute_spectral_envelope_smoothness(signal)

    signal_features = np.array([
        jitter_local, jitter_rap, jitter_ppq5,
        shimmer_local, shimmer_apq3, shimmer_apq5,
        hnr,
        f0_range, f0_std, f0_delta_mean, f0_delta_std,
        phase_mean, phase_std,
        spec_smoothness,
    ])

    # New features (50 total)
    cqcc = compute_cqcc(signal)
    cqcc_agg = np.concatenate([cqcc.mean(axis=0), cqcc.std(axis=0)])  # 40

    group_delay_feats = compute_group_delay(signal)  # 4

    mod_spec_feats = compute_modulation_spectrum(signal)  # 6

    return np.concatenate([frame_features, signal_features, cqcc_agg, group_delay_feats, mod_spec_feats])


def validate_features(X):
    if X.shape[0] == 0:
        raise RuntimeError("FAILURE: Feature matrix is EMPTY.")
    sample_stds = X.std(axis=0)
    dead_features = (sample_stds < 1e-6).sum()
    if dead_features > X.shape[1] * 0.5:
        raise RuntimeError(f"FAILURE: {dead_features}/{X.shape[1]} features are constant.")
    if not np.isfinite(X).all():
        # Replace NaN/Inf with 0 rather than failing
        log.warning(f"Found {(~np.isfinite(X)).sum()} non-finite values, replacing with 0")
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    log.info(f"Feature validation passed: shape={X.shape}, dead_features={dead_features}")
    return True


def _extract_single(sig):
    """Wrapper for multiprocessing — extracts features from one signal."""
    try:
        feat = extract_features_from_signal(sig)
        return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        # 154 = expected feature dimension (hardcoded fallback for subprocess safety)
        return np.zeros(154, dtype=np.float64)


def extract_features_parallel(signals, n_workers=None):
    """
    Extract features from all signals using multiprocessing.
    Uses all available CPU cores by default.
    """
    import multiprocessing as mp

    n = len(signals)
    log.info(f"Extracting features for {n} signals (single-threaded)...")

    features = []
    for i, sig in enumerate(signals):
        feat = _extract_single(sig)
        features.append(feat)
        if (i + 1) % 200 == 0:
            log.info(f"  {i+1}/{n} done")

    log.info(f"  {n}/{n} done")
    return np.stack(features).astype(np.float32)


def run_feature_extraction(processed_dir, out_dir):
    signals_path = os.path.join(processed_dir, "signals.npy")
    labels_path  = os.path.join(processed_dir, "labels.npy")

    if not os.path.exists(signals_path):
        raise FileNotFoundError(f"Missing {signals_path}. Run preprocess.py first.")

    signals = np.load(signals_path)
    labels  = np.load(labels_path)

    X = extract_features_parallel(signals)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = labels

    validate_features(X)

    os.makedirs(out_dir, exist_ok=True)
    dataset = {"X": X, "y": y, "feature_names": FEATURE_NAMES}
    out_path = os.path.join(out_dir, "features.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(dataset, f)

    log.info(f"Saved features: {out_path}  shape={X.shape}")
    log.info(f"Feature dim: {X.shape[1]} (expected 154)")

    return X, y


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract voice features")
    parser.add_argument("--processed_dir", default="data/processed")
    parser.add_argument("--out_dir", default="data/processed")
    args = parser.parse_args()

    run_feature_extraction(args.processed_dir, args.out_dir)
    log.info("Feature extraction complete.")
