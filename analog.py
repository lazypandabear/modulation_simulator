"""
Analog modulation: AM, DSB-SC, SSB (upper sideband), FM and PM.

The record is exactly N_PERIODS periods of the message fundamental and the
carrier is snapped to a whole number of cycles in that record, so the signal
is periodic: FFT lines land exactly on bins (no leakage), and the Hilbert
transform and filters used by the demodulators have no edge effects.

The noise level is set by the baseband reference SNR used in textbooks
(Haykin, Lathi):  gamma = S_i / (N0 * W), where S_i is the received signal
power and W the message bandwidth.
"""
import math

import numpy as np
from scipy.signal import hilbert
from scipy.special import jv

TYPES = ("AM", "DSB", "SSB", "FM", "PM")
MESSAGES = ("sine", "square", "triangle", "two_tone")
N_PERIODS = 40       # message periods in the record (resolution fm / 40)
PLOT_PERIODS = 3


def message_components(kind, fm):
    """Return [(amplitude, frequency)] of sine components, peak-normalised
    later. Square and triangle are band-limited to the 9th harmonic."""
    if kind == "square":
        comps = [(4 / (math.pi * n), n * fm) for n in (1, 3, 5, 7, 9)]
    elif kind == "triangle":
        comps = [((-1) ** ((n - 1) // 2) * 8 / (math.pi ** 2 * n ** 2), n * fm)
                 for n in (1, 3, 5, 7, 9)]
    elif kind == "two_tone":
        comps = [(0.6, fm), (0.4, 2.5 * fm)]
    else:
        comps = [(1.0, fm)]
    return comps


def lowpass(x, fs, cutoff):
    """Ideal (FFT brick-wall) low-pass filter; exact for periodic records."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    X[f > cutoff] = 0
    return np.fft.irfft(X, n=len(x))


def bandpass(x, fs, f_lo, f_hi):
    """Ideal (FFT) band-pass filter."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    X[(f < f_lo) | (f > f_hi)] = 0
    return np.fft.irfft(X, n=len(x))


def _sdr_db(estimate, reference):
    """Output signal-to-(noise + distortion) ratio after a best-fit gain."""
    g = np.dot(estimate, reference) / np.dot(reference, reference)
    err = estimate - g * reference
    pe = np.mean(err ** 2)
    if pe <= 0:
        return float("inf"), g
    return 10 * math.log10(np.mean((g * reference) ** 2) / pe), g


def run(params):
    kind = params.get("type", "AM").upper()
    if kind not in TYPES:
        raise ValueError("Unknown analog modulation type")
    shape = params.get("message", "sine")
    if shape not in MESSAGES:
        shape = "sine"
    fm = float(params.get("fm_hz", 1000.0))
    fc_req = float(params.get("fc_hz", 20000.0))
    mu = float(params.get("mu", 0.5))
    dev = float(params.get("freq_dev_hz", 5000.0))
    beta_pm = float(params.get("beta_pm", 2.0))
    add_noise = bool(params.get("noise", False))
    snr_db = float(params.get("snr_db", 30.0))
    phase_err = math.radians(float(params.get("phase_err_deg", 0.0)))
    Ac = 1.0
    notes = []

    if not (fm > 0) or not (fc_req > 0):
        raise ValueError("Frequencies must be positive.")
    if fc_req / fm > 60:
        fc_req = 60 * fm
        notes.append("Carrier limited to 60× the message frequency so the "
                     "waveform stays readable.")
    if kind == "FM" and dev / fm > 25:
        dev = 25 * fm
        notes.append("Frequency deviation limited to 25× the message frequency.")

    comps = message_components(shape, fm)
    W = max(f for _, f in comps)

    # Dense evaluation to normalise the message to unit peak
    tt = np.linspace(0, 1 / fm, 4096, endpoint=False)
    raw = sum(a * np.sin(2 * math.pi * f * tt) for a, f in comps)
    peak = np.max(np.abs(raw))
    comps = [(a / peak, f) for a, f in comps]
    dmax = np.max(np.abs(sum(a * 2 * math.pi * f * np.cos(2 * math.pi * f * tt)
                             for a, f in comps)))

    # Transmission bandwidth (theory)
    if kind == "AM" or kind == "DSB":
        BT = 2 * W
        bt_text = "2W"
    elif kind == "SSB":
        BT = W
        bt_text = "W"
    elif kind == "FM":
        BT = 2 * (dev + W)
        bt_text = "Carson's rule 2(Δf + W)"
    else:
        dev_eq = beta_pm * dmax / (2 * math.pi)
        BT = 2 * (dev_eq + W)
        bt_text = "Carson's rule 2(Δf + W), Δf = kp·max|dm/dt| / 2π"

    # Record and sampling
    T = N_PERIODS / fm
    fc = round(fc_req * T) / T
    if abs(fc - fc_req) > 1e-9:
        notes.append(f"Carrier set to {fc:g} Hz so it fits a whole number of "
                     "cycles in the record.")
    fmax = fc + BT / 2 + (3 * W if kind in ("FM", "PM") else 0)
    K = int(math.ceil(16 * fmax / fm))
    fs = K * fm
    N = N_PERIODS * K
    t = np.arange(N) / fs
    if fc < BT / 2:
        notes.append("The carrier is below half the transmission bandwidth, so "
                     "the lower sideband folds past 0 Hz. Raise the carrier.")

    m = sum(a * np.sin(2 * math.pi * f * t) for a, f in comps)
    m_hat = sum(-a * np.cos(2 * math.pi * f * t) for a, f in comps)   # Hilbert
    m_int = sum(-a * np.cos(2 * math.pi * f * t) / (2 * math.pi * f) for a, f in comps)
    wc = 2 * math.pi * fc

    if kind == "AM":
        s = Ac * (1 + mu * m) * np.cos(wc * t)
        env = Ac * (1 + mu * m)
    elif kind == "DSB":
        s = Ac * m * np.cos(wc * t)
        env = Ac * m
    elif kind == "SSB":
        s = Ac * (m * np.cos(wc * t) - m_hat * np.sin(wc * t))
        env = Ac * np.sqrt(m ** 2 + m_hat ** 2)
    elif kind == "FM":
        phi = 2 * math.pi * dev * m_int
        s = Ac * np.cos(wc * t + phi)
        env = None
    else:
        phi = beta_pm * m
        s = Ac * np.cos(wc * t + phi)
        env = None

    Si = float(np.mean(s ** 2))
    rng = np.random.default_rng(int(params.get("seed", 1)))
    if add_noise:
        n0 = Si / (10 ** (snr_db / 10) * W)
        r = s + math.sqrt(n0 / 2 * fs) * rng.standard_normal(N)
    else:
        r = s.copy()

    # ---- receiver --------------------------------------------------------
    # Pre-detection (IF) band-pass filter: a real receiver only lets the
    # transmission band through before the detector.
    if kind == "SSB":
        band = (fc - 0.05 * W, fc + 1.1 * W)
    else:
        band = (fc - 0.55 * BT - 0.05 * W, fc + 0.55 * BT + 0.05 * W)
    rf = bandpass(r, fs, *band)

    cutoff = 1.05 * W                       # post-detection filter = W
    wide = min(fc / 2, 10 * W)              # wider filter to show distortion
    z = hilbert(rf)
    extra_trace = None
    env_distortion = None
    if kind == "AM":
        demod_label = "Envelope detector"
        scale = Ac * mu if mu > 0 else 1
        e_w = lowpass(np.abs(z), fs, wide)
        y = (e_w - np.mean(e_w)) / scale              # what is plotted
        e_n = lowpass(np.abs(z), fs, cutoff)
        y_meas = (e_n - np.mean(e_n)) / scale         # what is measured
        e_clean = lowpass(np.abs(hilbert(s)), fs, wide)
        env_distortion, _ = _sdr_db(e_clean - np.mean(e_clean), m)
    elif kind in ("DSB", "SSB"):
        demod_label = "Coherent detector (local carrier)"
        y = lowpass(rf * 2 * np.cos(wc * t + phase_err), fs, cutoff) / Ac
        y_meas = y
        ev = lowpass(np.abs(z), fs, wide)
        ev = ev - np.mean(ev)
        extra_trace = {"label": "Envelope detector (for comparison)",
                       "y": (ev / (np.max(np.abs(ev)) or 1)).tolist()}
    elif kind == "FM":
        demod_label = "Frequency discriminator"
        bb = z * np.exp(-1j * wc * t)
        ph = np.unwrap(np.angle(bb))
        finst = np.gradient(ph) * fs / (2 * math.pi)
        y = lowpass(finst - np.mean(finst), fs, cutoff) / (dev if dev > 0 else 1)
        y_meas = y
    else:
        demod_label = "Phase detector"
        bb = z * np.exp(-1j * wc * t)
        ph = np.unwrap(np.angle(bb))
        y = lowpass(ph - np.mean(ph), fs, cutoff) / (beta_pm if beta_pm > 0 else 1)
        y_meas = y

    sdr, gain = _sdr_db(y_meas, m)
    if env_distortion is not None and env_distortion < 60:
        # combine in-band noise with the envelope (harmonic) distortion
        sdr = -10 * math.log10(10 ** (-sdr / 10) + 10 ** (-env_distortion / 10))

    # ---- spectrum (exact lines: periodic record, rectangular window) ------
    X = np.fft.rfft(s if not add_noise else r)
    f = np.fft.rfftfreq(N, 1 / fs)
    amp = 2 * np.abs(X) / N
    amp[0] /= 2
    half = max(BT / 2 * 1.6, 4 * W)
    sel = (f >= max(0.0, fc - half)) & (f <= fc + half)
    pw = amp ** 2 / 2
    inside = (f >= fc - BT / 2 - 1e-9) & (f <= fc + BT / 2 + 1e-9)
    frac_in_bt = float(np.sum(pw[inside]) / np.sum(pw[1:]))
    if not add_noise:
        frac_clean = frac_in_bt
    else:
        Xs = 2 * np.abs(np.fft.rfft(s)) / N
        pws = Xs ** 2 / 2
        frac_clean = float(np.sum(pws[inside]) / np.sum(pws[1:]))

    theory_lines = []
    if shape == "sine":
        if kind == "AM":
            theory_lines = [(fc, Ac), (fc - fm, mu * Ac / 2), (fc + fm, mu * Ac / 2)]
        elif kind == "DSB":
            theory_lines = [(fc - fm, Ac / 2), (fc + fm, Ac / 2)]
        elif kind == "SSB":
            theory_lines = [(fc + fm, Ac)]
        else:
            beta = dev / fm if kind == "FM" else beta_pm
            nmax = int(beta + 6)
            theory_lines = [(fc + n * fm, Ac * abs(jv(n, beta)))
                            for n in range(-nmax, nmax + 1) if fc + n * fm > 0]

    # ---- plots (first few message periods) ---------------------------------
    nplot = PLOT_PERIODS * K
    step = max(1, nplot // 5000)
    sl = slice(0, nplot, step)
    out = {
        "type": kind,
        "notes": notes,
        "time": {
            "t": t[sl].tolist(),
            "m": m[sl].tolist(),
            "s": s[sl].tolist(),
            "r": r[sl].tolist() if add_noise else None,
            "env": env[sl].tolist() if env is not None else None,
            "env_neg": (-env[sl]).tolist() if env is not None and kind != "SSB" else None,
            "y": y[sl].tolist(),
            "extra": ({"label": extra_trace["label"],
                       "y": np.asarray(extra_trace["y"])[sl].tolist()}
                      if extra_trace else None),
            "demod_label": demod_label,
        },
        "spectrum": {
            "f": f[sel].tolist(),
            "a": amp[sel].tolist(),
            "theory": [{"x": a, "y": b} for a, b in theory_lines],
            "band": [fc - BT / 2, fc + BT / 2] if kind != "SSB" else [fc, fc + W],
            "fc": fc,
        },
    }

    Pm = float(np.mean(m ** 2))
    gamma = 10 ** (snr_db / 10)
    metrics = [
        {"label": "Message bandwidth W", "value": f"{W:g} Hz"},
        {"label": "Carrier fc", "value": f"{fc:g} Hz"},
        {"label": f"Transmission bandwidth ({bt_text})", "value": f"{BT:g} Hz"},
        {"label": "Sample rate fs (Nyquist needs > 2·f_max)",
         "value": f"{fs:g} Hz  (2·f_max ≈ {2 * fmax:g} Hz) ✓"},
    ]
    theory_snr = None
    if kind == "AM":
        eff = mu ** 2 * Pm / (1 + mu ** 2 * Pm)
        metrics += [
            {"label": "Modulation index μ", "value": f"{mu:.2f}" + (
                "  — OVERMODULATED (μ > 1): envelope no longer follows the message"
                if mu > 1 else "")},
            {"label": "Carrier power", "value": f"{Ac ** 2 / 2:.3f} W (1 Ω)"},
            {"label": "Sideband power", "value": f"{Ac ** 2 * mu ** 2 * Pm / 2:.3f} W"},
            {"label": "Power efficiency η = μ²Pm / (1 + μ²Pm)", "value": f"{100 * eff:.1f} %"},
        ]
        theory_snr = eff * gamma
        metrics.append({"label": "Envelope distortion (signal-to-distortion, no noise)",
                        "value": "none" if env_distortion > 60 else f"{env_distortion:.1f} dB"})
    elif kind == "DSB":
        metrics += [{"label": "Carrier", "value": "suppressed (no carrier line)"},
                    {"label": "Detector gain cos(φe)", "value": f"{math.cos(phase_err):.3f}"}]
        theory_snr = gamma
    elif kind == "SSB":
        metrics += [{"label": "Sidebands sent", "value": "upper only (half the bandwidth of DSB)"}]
        theory_snr = gamma
    elif kind == "FM":
        beta = dev / W
        metrics += [
            {"label": "Peak frequency deviation Δf", "value": f"{dev:g} Hz"},
            {"label": "Modulation index β = Δf / W", "value": f"{beta:.2f}  ({'narrowband' if beta < 0.3 else 'wideband'} FM)"},
            {"label": "Power inside Carson bandwidth", "value": f"{100 * frac_clean:.1f} %"},
        ]
        theory_snr = 3 * beta ** 2 * Pm * gamma
    else:
        metrics += [
            {"label": "Peak phase deviation β = kp·max|m|", "value": f"{beta_pm:.2f} rad"},
            {"label": "Equivalent peak frequency deviation", "value": f"{dev_eq:.1f} Hz"},
            {"label": "Power inside Carson bandwidth", "value": f"{100 * frac_clean:.1f} %"},
        ]
        theory_snr = beta_pm ** 2 * Pm * gamma
    metrics.append({"label": "Measured output SNR (noise + distortion)",
                    "value": "∞ (perfect)" if sdr == float("inf") or sdr > 99 else f"{sdr:.1f} dB"})
    if add_noise:
        metrics.append({"label": "Input reference SNR γ = Si / (N0·W)", "value": f"{snr_db:.1f} dB"})
        metrics.append({"label": "Textbook output SNR (above threshold)",
                        "value": f"{10 * math.log10(theory_snr):.1f} dB"})
        if kind in ("FM", "PM"):
            cnr = Si / (Si / (gamma * W) * BT)
            metrics.append({"label": "Carrier-to-noise ratio in BT",
                            "value": f"{10 * math.log10(cnr):.1f} dB" + (
                                "  — below ~10 dB: FM threshold effect (clicks)" if cnr < 10 else "")})
    out["metrics"] = metrics
    out["sample_rate"] = fs
    return out
