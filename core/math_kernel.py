# core/math_kernel.py
"""Low-level numeric routines: bandpass filtering, channel quality metrics, and MBLL inversion."""
import numpy as np
from scipy.signal import butter, sosfiltfilt


def butter_bandpass_filter(data, lowcut=0.01, highcut=0.3, fs=6.6, order=5):
    """
    Applies a zero-phase (forward-backward) Butterworth bandpass filter along
    axis 0, using second-order sections for numerical stability.
    """
    sos = butter(order, [lowcut, highcut], fs=fs, btype='bandpass', output="sos")
    return sosfiltfilt(sos, data, axis=0)


def butter_lowpass_filter(data, cutoff, fs, order=3, padlen=None):
    """
    Zero-phase (forward-backward) Butterworth low-pass filter along axis 0,
    using second-order sections like butter_bandpass_filter.

    Args:
        data: (n_samples,) or (n_samples, n_channels) array.
        cutoff: cut-off frequency (Hz); must be below fs / 2.
        fs: sampling rate (Hz).
        order: filter order.
        padlen: edge padding passed to sosfiltfilt (None = scipy's default,
            0 = no padding, which works on buffers of any length).
    """
    sos = butter(order, cutoff, fs=fs, btype='lowpass', output="sos")
    return sosfiltfilt(sos, data, axis=0, padlen=padlen)


def bandpass_min_samples(lowcut=0.01, highcut=0.3, fs=6.6, order=5):
    """
    Minimum number of samples butter_bandpass_filter can process: sosfiltfilt's
    default edge padding (3 * ntaps) must be strictly shorter than the signal.
    Mirrors scipy's own padlen computation so callers can check up front.
    """
    sos = butter(order, [lowcut, highcut], fs=fs, btype='bandpass', output="sos")
    ntaps = 2 * sos.shape[0] + 1
    ntaps -= min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum())
    return 3 * ntaps + 1


def calculate_scalp_coupling_index(w1_series, w2_series):
    """
    Scalp coupling index: Pearson correlation between the two wavelength
    signals of one optode pair (good skin contact -> highly correlated).
    Computed on the signals as given (no cardiac-band prefiltering).
    Returns 0.0 if either signal is flat.
    """
    if w1_series.std() > 0 and w2_series.std() > 0:
        return np.corrcoef(w1_series, w2_series)[0, 1]
    return 0.0


def calculate_coefficient_of_variation(series):
    """
    Coefficient of Variation (std / mean, in %), used by SQA to flag noisy
    channels. Accepts one channel (Series -> float) or a DataFrame of channels
    (-> Series of per-column CVs, computed at once). A zero mean gives inf.
    """
    mean_val = series.mean()
    if np.ndim(mean_val) == 0:
        if mean_val != 0:
            return (series.std() / mean_val) * 100.0
        return float('inf')
    cv = (series.std() / mean_val) * 100.0
    return cv.where(mean_val != 0, float('inf'))


def apply_mbll_inversion(od_w1, od_w2, e_inv):
    """
    Converts optical density changes at two wavelengths into concentration
    changes via the Modified Beer-Lambert Law.

    e_inv is the inverse of the 2x2 extinction matrix whose rows are
    [e_HbO, e_HbR] per wavelength. Returns a 2 x N array: row 0 = delta HbO,
    row 1 = delta HbR. No pathlength/DPF scaling is applied, so values are
    relative (concentration x pathlength), not absolute concentrations.
    """
    return e_inv @ np.vstack([od_w1, od_w2])


def optical_density(intensity):
    """
    Converts raw light intensity to optical density.

    Per channel (column): OD = -ln(I / mean(I)). If any intensity is <= 0
    (hardware/motion artifacts), all values are first replaced by their
    absolute value and then clipped from below at the smallest non-zero
    per-channel minimum, so the log is always defined.

    Args:
        intensity: (n_samples, n_channels) array of raw intensities.
    Returns:
        (od, n_non_positive): the OD array and how many samples were <= 0.
    """
    data = np.array(intensity, dtype=float)
    n_non_positive = int(np.sum(data <= 0))
    if n_non_positive:
        data = np.abs(data)
        min_ = np.inf
        for channel_min in data.min(axis=0):
            min_ = min(min_, channel_min or min_)
        data = np.maximum(data, min_)
    return -np.log(data / data.mean(axis=0)), n_non_positive


def short_channel_regression(long_signal, short_signal):
    """
    Removes from a long channel the systemic (scalp) component it shares
    with a short-separation channel, by least-squares regression:

        alpha = <A_s, A_l> / <A_s, A_s>        (Scholkmann et al. 2014, Eq. 27)
        A_l'  = A_l - alpha * A_s              (Scholkmann et al. 2014, Eq. 26)

    where A_l is the long channel and A_s the short channel, both 1-D series
    of equal length (optical density or concentration changes).

    Returns:
        (corrected_long_signal, alpha). A short signal that is all zeros
        gives alpha = 0 and the long signal unchanged.

    Reference: Scholkmann F. et al. (2014), "A review on continuous wave
    functional near-infrared spectroscopy and imaging instrumentation and
    methodology", NeuroImage 85, 6-27.
    """
    long_signal = np.asarray(long_signal, dtype=float)
    short_signal = np.asarray(short_signal, dtype=float)
    denom = np.dot(short_signal, short_signal)
    alpha = np.dot(short_signal, long_signal) / denom if denom > 0 else 0.0
    return long_signal - alpha * short_signal, alpha


# TDDR constants, as in the reference implementation.
TDDR_LOWPASS_HZ = 0.5      # Split into low (corrected) and high (kept as is) frequencies
TDDR_LOWPASS_ORDER = 3
TDDR_TUKEY_TUNING = 4.685  # Tukey biweight tuning constant
TDDR_MAX_ITERATIONS = 50
# Channels processed together: small enough for one block's arrays to stay in
# CPU cache, large enough to amortize Python overhead (fastest in benchmarks).
TDDR_BLOCK_CHANNELS = 32


def _row_median(a):
    """
    Median of each row - identical to np.median(a, axis=1), but with one
    partition (plus a max over the lower half for even lengths) instead of
    two, which is 2-6x faster on long rows.
    """
    m = a.shape[1] // 2
    part = np.partition(a, m, axis=1)
    upper = part[:, m]
    if a.shape[1] % 2:
        return upper
    return (part[:, :m].max(axis=1) + upper) / 2


def _tddr_weights(deriv):
    """
    TDDR robust weighting (Tukey biweight, iteratively reweighted) of each
    row of deriv (channels x samples, C-contiguous). Each channel iterates
    until its weighted mean converges to machine precision, its spread is
    zero (it then keeps its previous weights) or TDDR_MAX_ITERATIONS is hit.

    Returns:
        (weights, mu): per-sample weights and the robust mean of each row.
    """
    n_rows = deriv.shape[0]
    weights = np.ones_like(deriv)
    mu = np.full(n_rows, np.inf)
    tolerance = np.sqrt(np.finfo(float).eps)
    active = np.ones(n_rows, dtype=bool)
    for _ in range(TDDR_MAX_ITERATIONS):
        rows = np.flatnonzero(active)
        if not rows.size:
            break
        d, w = deriv[rows], weights[rows]
        mu_prev = mu[rows]
        mu_new = np.einsum('ij,ij->i', w, d) / w.sum(axis=1)
        mu[rows] = mu_new
        dev = np.abs(d - mu_new[:, None])
        sigma = 1.4826 * _row_median(dev)
        flat = sigma == 0
        active[rows[flat]] = False
        keep = ~flat
        if not keep.any():
            break
        # Tukey biweight: w = ((1 - r^2) * (r < 1))^2, computed in place.
        r = dev[keep] / (sigma[keep] * TDDR_TUKEY_TUNING)[:, None]
        np.multiply(r, r, out=r)
        np.subtract(1.0, r, out=r)
        np.maximum(r, 0.0, out=r)
        np.multiply(r, r, out=r)
        weights[rows[keep]] = r
        mu_keep, prev_keep = mu_new[keep], mu_prev[keep]
        with np.errstate(invalid='ignore'):
            converged = np.abs(mu_keep - prev_keep) < tolerance * np.maximum(np.abs(mu_keep), np.abs(prev_keep))
        active[rows[keep][converged]] = False
    return weights, mu


def tddr(signals, fs):
    """
    Temporal Derivative Distribution Repair: removes baseline shifts and
    spike (motion) artifacts without user-tuned parameters.

    Reference: Fishburn F.A., Ludlum R.S., Vaidya C.J., & Medvedev A.V.
    (2019). Temporal Derivative Distribution Repair (TDDR): A motion
    correction method for fNIRS. NeuroImage, 184, 171-179.
    https://doi.org/10.1016/j.neuroimage.2018.09.025

    Per channel, as in the paper's reference implementation: the
    (mean-removed) signal is split by a zero-phase 0.5 Hz, order-3
    Butterworth low-pass (butter_lowpass_filter, no edge padding) into a low-
    and a high-frequency part; the temporal derivative of the low part gets
    robust weights by iteratively reweighted Tukey biweight estimation (tuning
    4.685, sigma = 1.4826 x median absolute deviation, at most 50 iterations,
    stopping at machine precision); the centered, weighted derivative is
    integrated back and centered, and the high part and the mean are added
    back.

    Optimized: all channels are filtered in one call; the reweighting runs
    on channel blocks (TDDR_BLOCK_CHANNELS) in a channels-first layout so each
    block stays in CPU cache, each channel keeping its own convergence state,
    with a faster exact median. Results equal running the algorithm channel
    by channel (to floating-point rounding). Intended for optical density
    (also usable on HbO/HbR).

    Args:
        signals: (n_samples,) or (n_samples, n_channels) array.
        fs: sampling rate (Hz). Below 1 Hz (cut-off at or above Nyquist) no
            low-pass split is made and the whole signal is corrected.
    Returns:
        Corrected array of the same shape (float64).
    """
    x = np.array(signals, dtype=float)
    one_dim = x.ndim == 1
    if one_dim:
        x = x[:, None]
    n_samples, n_channels = x.shape
    if n_samples < 2 or n_channels == 0:
        return x[:, 0] if one_dim else x

    mean = x.mean(axis=0)
    x -= mean
    if TDDR_LOWPASS_HZ * 2 / fs < 1:
        low = butter_lowpass_filter(x, TDDR_LOWPASS_HZ, fs, TDDR_LOWPASS_ORDER, padlen=0)
    else:
        low = x
    high = x - low

    deriv = np.ascontiguousarray(np.diff(low, axis=0).T)  # channels x samples
    corrected = np.empty_like(deriv)
    for start in range(0, n_channels, TDDR_BLOCK_CHANNELS):
        block = deriv[start:start + TDDR_BLOCK_CHANNELS]
        weights, mu = _tddr_weights(block)
        corrected[start:start + TDDR_BLOCK_CHANNELS] = weights * (block - mu[:, None])

    low_corrected = np.zeros((n_samples, n_channels))
    np.cumsum(corrected.T, axis=0, out=low_corrected[1:])
    low_corrected -= low_corrected.mean(axis=0)
    out = low_corrected + high + mean
    return out[:, 0] if one_dim else out


def linear_detrend(signals):
    """
    Removes each column's least-squares straight line (offset and slope)
    over the whole buffer; rows are samples, columns are channels.

    The standard linear detrend (same result as scipy.signal.detrend with
    type='linear', axis=0), computed as one projection on a centred,
    unit-norm time regressor: x - t (t^T x) after mean removal. A single
    sample is returned unchanged rather than zeroed.

    Returns a new float array; the input is not modified.
    """
    x = np.array(signals, dtype=float)  # always a copy
    n = x.shape[0]
    if n < 2:
        return x
    x -= x.mean(axis=0)
    t = np.arange(n, dtype=float)
    t -= t.mean()
    t /= np.sqrt(t @ t)
    x -= np.outer(t, t @ x)
    return x
