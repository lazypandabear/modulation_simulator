"""
Waveform-level simulation of digital modulation over an AWGN channel.

Linear schemes (ASK, PSK, QAM)
    bits -> Gray mapping -> pulse shaping (rectangular or root-raised-cosine)
    -> I/Q modulator s(t) = I(t) cos(2 pi fc t) - Q(t) sin(2 pi fc t)
    -> AWGN -> matched filter -> sample once per symbol -> minimum distance.

M-FSK
    continuous-phase FSK with tone spacing h * Rs, non-coherent detection
    with a bank of M correlators (energy detector).

CSS (LoRa-style chirp spread spectrum)
    symbol = cyclic shift of an up-chirp spanning bandwidth B = M * Rs,
    detection = multiply by a down-chirp, FFT, pick the largest bin.

Everything is normalised so that Es/N0 at the detector equals the value the
user selects, which is what the theoretical curves in ber.py assume.
"""
import json
import math
import os
from functools import lru_cache

import numpy as np
from scipy.signal import fftconvolve, welch

import ber as theory
from modulation import (bits_to_symbols, constellation, count_bit_errors,
                        decision_boundaries, detect, gray_decode, gray_encode,
                        symbol_to_bits)

ORDERS = {
    "ASK": [2, 4, 8, 16],
    "PSK": [2, 4, 8, 16, 32, 64],
    "QAM": [4, 8, 16, 32, 64, 128, 256, 512, 1024],
    "FSK": [2, 4, 8, 16],
    "CSS": [32, 64, 128, 256, 512, 1024],
}
LINEAR = ("ASK", "PSK", "QAM")
SPS_RX = 8               # baseband samples per symbol for the detector
RRC_SPAN = 16            # RRC filter length in symbols
MAX_PLOT_SYMBOLS = 16
FRAME_BITS = 12000       # 1500-byte frame used for the goodput curve


# --------------------------------------------------------------------------
# Pulse shaping
# --------------------------------------------------------------------------
def rrc_taps(alpha, sps, span=RRC_SPAN):
    """Unit-energy root-raised-cosine impulse response."""
    n = np.arange(-span * sps // 2, span * sps // 2 + 1)
    t = n / sps
    h = np.empty_like(t, dtype=float)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[i] = 1 - alpha + 4 * alpha / math.pi
        elif alpha > 0 and abs(abs(4 * alpha * ti) - 1) < 1e-9:
            h[i] = alpha / math.sqrt(2) * (
                (1 + 2 / math.pi) * math.sin(math.pi / (4 * alpha))
                + (1 - 2 / math.pi) * math.cos(math.pi / (4 * alpha)))
        else:
            h[i] = (math.sin(math.pi * ti * (1 - alpha))
                    + 4 * alpha * ti * math.cos(math.pi * ti * (1 + alpha))) / (
                math.pi * ti * (1 - (4 * alpha * ti) ** 2))
    return h / math.sqrt(np.sum(h ** 2))


def pulse(kind, alpha, sps):
    """Return (taps, delay) where delay is the index of the pulse centre
    (for a rectangular pulse, its start)."""
    if kind == "rect":
        return np.ones(sps) / math.sqrt(sps), 0
    taps = rrc_taps(alpha, sps)
    return taps, (len(taps) - 1) // 2


def shape(symbols, taps, sps):
    up = np.zeros(len(symbols) * sps, dtype=complex)
    up[::sps] = symbols
    return fftconvolve(up, taps)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def awgn(n, var, rng):
    """Complex Gaussian noise with total variance var per sample."""
    return math.sqrt(var / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


def psd_db(x, fs, nseg, onesided=True, fmin=None, fmax=None, max_points=1200):
    """Welch PSD normalised to 0 dB at its peak, plus 99 % occupied band."""
    nseg = int(min(nseg, len(x)))
    f, p = welch(x, fs=fs, window="hann", nperseg=nseg,
                 return_onesided=onesided, scaling="density")
    if not onesided:
        f = np.fft.fftshift(f)
        p = np.fft.fftshift(p)
    cum = np.cumsum(p)
    cum /= cum[-1]
    lo = f[np.searchsorted(cum, 0.005)]
    hi = f[min(np.searchsorted(cum, 0.995), len(f) - 1)]
    sel = np.ones_like(f, dtype=bool)
    if fmin is not None:
        sel &= f >= fmin
    if fmax is not None:
        sel &= f <= fmax
    f, p = f[sel], p[sel]
    pdb = 10 * np.log10(np.maximum(p / p.max(), 1e-12))
    step = max(1, len(f) // max_points)
    return f[::step], pdb[::step], float(lo), float(hi)


def _ber_or_bound(errors, nbits):
    if errors > 0:
        return errors / nbits, False
    return 3.0 / nbits, True    # rule of three: 95 % upper bound


def _fmt_ber(value, bound):
    return (f"< {value:.1e} (no errors seen)" if bound else f"{value:.2e}")


# --------------------------------------------------------------------------
# Per-scheme simulators returning detected symbols for a block of symbols
# --------------------------------------------------------------------------
def _fsk_freqs(M, h, Rs):
    idx = np.arange(M)
    return (idx - (M - 1) / 2) * h * Rs            # tone for position idx


def _fsk_sps(M, h):
    need = 4 * ((M - 1) * h + 2)
    return int(max(16, 2 ** math.ceil(math.log2(need))))


def fsk_baseband(symbols, M, h, Rs, sps):
    """Continuous-phase FSK complex baseband (unit amplitude)."""
    freqs = _fsk_freqs(M, h, Rs)[gray_decode(np.asarray(symbols))]
    finst = np.repeat(freqs, sps)
    fs = sps * Rs
    phase = 2 * math.pi * np.concatenate([[0.0], np.cumsum(finst)[:-1]]) / fs
    return np.exp(1j * phase), finst


def fsk_detect(r, M, h, Rs, sps):
    """Non-coherent detection: |correlation| with each tone over a symbol."""
    n = np.arange(sps)
    tones = np.exp(-2j * math.pi * np.outer(n, _fsk_freqs(M, h, Rs)) / (sps * Rs))
    z = np.abs(r.reshape(-1, sps) @ tones)          # (Nsym, M)
    pos = np.argmax(z, axis=1)
    return gray_encode(pos), z


def css_baseband(symbols, M):
    """LoRa-style chirps, critically sampled at fs = B (one sample per chip)."""
    n = np.arange(M)
    shifts = gray_decode(np.asarray(symbols))
    out = np.exp(2j * math.pi * (n[None, :] ** 2 / (2 * M)
                                 + (shifts[:, None] / M - 0.5) * n[None, :]))
    return out.reshape(-1)


def css_detect(r, M):
    n = np.arange(M)
    down = np.exp(-2j * math.pi * (n ** 2 / (2 * M) - 0.5 * n))
    spec = np.abs(np.fft.fft(r.reshape(-1, M) * down[None, :], axis=1))
    return gray_encode(np.argmax(spec, axis=1)), spec


def simulate_block(scheme, M, esn0, nsym, rng, pulse_kind="rect", alpha=0.35,
                   h=1.0):
    """Transmit nsym random symbols at the given Es/N0 (linear) through the
    full waveform chain and return (tx_symbols, rx_symbols, extra)."""
    tx = rng.integers(0, M, nsym)
    if scheme in LINEAR:
        pts = constellation(scheme, M)
        taps, _ = pulse(pulse_kind, alpha, SPS_RX)
        x = shape(pts[tx], taps, SPS_RX)
        r = x + awgn(len(x), 1.0 / esn0, rng)       # Es = 1  ->  N0 = 1/esn0
        y = fftconvolve(r, taps[::-1])              # matched filter
        first = len(taps) - 1                       # peak of symbol 0
        samples = y[first:first + nsym * SPS_RX:SPS_RX]
        return tx, detect(scheme, M, samples), {"y": y, "samples": samples,
                                               "first": first}
    if scheme == "FSK":
        Rs = 1.0
        sps = _fsk_sps(M, h)
        x, _ = fsk_baseband(tx, M, h, Rs, sps)
        r = x + awgn(len(x), sps / esn0, rng)       # Es = sps (unit amplitude)
        rx, z = fsk_detect(r, M, h, Rs, sps)
        return tx, rx, {"z": z}
    if scheme == "CSS":
        x = css_baseband(tx, M)
        r = x + awgn(len(x), M / esn0, rng)          # Es = M chips
        rx, spec = css_detect(r, M)
        return tx, rx, {"spec": spec}
    raise ValueError(scheme)


MC_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                       "ber_monte_carlo.json")
MC_EBN0 = list(range(-4, 31, 2))
FSK_H_VALUES = [round(0.25 * i, 2) for i in range(1, 13)]


def _mc_key(scheme, M, h):
    if scheme == "FSK":
        return f"FSK-{M}-h{h:g}"
    return f"{scheme}-{M}"


def compute_monte_carlo_curve(scheme, M, h=1.0, seed=12345):
    """Simulated BER at Eb/N0 = -4, -2, ... dB until a point shows no errors.

    Linear schemes use RRC (alpha = 0.35) pulses: with a matched filter the
    BER does not depend on the pulse shape, which the tests also check.
    """
    rng = np.random.default_rng(seed)
    k = int(math.log2(M))
    pts = []
    for eb_db in MC_EBN0:
        if scheme in LINEAR:
            budget = 200000
        elif scheme == "FSK":
            budget = int(min(100000, 4e6 / _fsk_sps(M, h)) * k)
        else:
            budget = int(min(100000, 8e6 / M) * k)
        nsym = max(200, budget // k)
        esn0 = 10 ** (eb_db / 10) * k
        tx, rx, _ = simulate_block(scheme, M, esn0, nsym, rng, "rrc", 0.35, h)
        err = count_bit_errors(tx, rx, k)
        if err == 0:
            break
        pts.append((float(eb_db), err / (nsym * k)))
    return pts


@lru_cache(maxsize=1)
def _mc_table():
    try:
        with open(MC_FILE) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


@lru_cache(maxsize=32)
def monte_carlo_curve(scheme, M, h):
    """Pre-computed curve (data/ber_monte_carlo.json, made by
    tools/precompute_ber.py) or, if absent, a smaller live run."""
    table = _mc_table()
    key = _mc_key(scheme, M, h)
    if key in table:
        return tuple(tuple(p) for p in table[key])
    return tuple(compute_monte_carlo_curve(scheme, M, h))


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------
def run(params):
    scheme = params.get("scheme", "QAM").upper()
    if scheme not in ORDERS:
        raise ValueError("Unknown modulation scheme")
    M = int(params.get("order", ORDERS[scheme][1 if scheme != "CSS" else 2]))
    if M not in ORDERS[scheme]:
        M = ORDERS[scheme][min(1, len(ORDERS[scheme]) - 1)]
    k = int(math.log2(M))
    Rb = float(params.get("bit_rate_mbps", 1.0)) * 1e6
    if not (Rb > 0):
        raise ValueError("Bit rate must be positive")
    eb_db = float(params.get("ebn0_db", 10.0))
    pulse_kind = params.get("pulse", "rrc")
    alpha = min(max(float(params.get("alpha", 0.35)), 0.1), 1.0)
    fc_ratio = float(params.get("fc_ratio", 4.0))
    h = min(max(float(params.get("fsk_h", 1.0)), 0.25), 3.0)
    show_noise = bool(params.get("show_noise", True))
    rng = np.random.default_rng(int(params.get("seed", 1)))

    notes = []
    bits = "".join(params.get("bits", "") .split())
    if any(c not in "01" for c in bits):
        raise ValueError("The data stream may only contain 0 and 1.")
    if not bits:
        bits = "".join(rng.choice(["0", "1"], 8 * k))
        notes.append("No data entered, so random bits were used.")
    if len(bits) % k:
        pad = k - len(bits) % k
        bits += "0" * pad
        notes.append(f"Added {pad} zero bit(s) so the stream splits into "
                     f"{k}-bit symbols.")
    user_syms = np.array(bits_to_symbols(bits, k))
    if len(user_syms) > 64:
        user_syms = user_syms[:64]
        bits = bits[:64 * k]
        notes.append("Only the first 64 symbols of the data stream are used.")

    Rs = Rb / k
    Ts = 1 / Rs
    esn0 = 10 ** (eb_db / 10) * k

    # ---- bandwidth reference -------------------------------------------
    if scheme in LINEAR:
        if pulse_kind == "rect":
            bw_ref = 2 * Rs
            bw_text = "2·Rs (null-to-null, rectangular pulses)"
        else:
            bw_ref = (1 + alpha) * Rs
            bw_text = f"(1 + α)·Rs = {1 + alpha:.2f}·Rs (absolute bandwidth of RRC pulses)"
    elif scheme == "FSK":
        bw_ref = (M - 1) * h * Rs + 2 * Rs
        bw_text = "≈ (M − 1)·Δf + 2·Rs (approximate)"
    else:
        bw_ref = M * Rs
        bw_text = "B = M·Rs = 2^SF·Rs (chirp sweep width)"

    # ---- carrier / sample-rate choice for the plotted passband ----------
    min_fc = {"FSK": ((M - 1) * h / 2 + 1.5), "CSS": 0}.get(
        scheme, (1 + alpha) / 2 + 0.5 if pulse_kind == "rrc" else 1.0)
    if scheme != "CSS" and fc_ratio < min_fc:
        notes.append(f"Carrier raised to {min_fc:.1f}×Rs so the signal "
                     "spectrum stays above 0 Hz.")
        fc_ratio = min_fc
    fc = fc_ratio * Rs

    result = {"scheme": scheme, "order": M, "k": k, "notes": notes}

    # ---- symbol table ---------------------------------------------------
    table = []
    if scheme in LINEAR:
        pts = constellation(scheme, M)
        for i, m in enumerate(user_syms[:32]):
            p = pts[m]
            amp, ph = abs(p), math.degrees(math.atan2(p.imag, p.real))
            table.append({"n": i, "bits": symbol_to_bits(m, k),
                          "I": round(float(p.real), 4),
                          "Q": round(float(p.imag), 4),
                          "desc": f"A = {amp:.3f}, φ = {ph:.1f}°"})
    elif scheme == "FSK":
        freqs = _fsk_freqs(M, h, Rs)[gray_decode(user_syms)]
        for i, (m, f) in enumerate(zip(user_syms[:32], freqs[:32])):
            table.append({"n": i, "bits": symbol_to_bits(m, k),
                          "desc": f"f = fc {'+' if f >= 0 else '−'} {abs(f) / Rs:.2f}·Rs"})
    else:
        for i, m in enumerate(user_syms[:32]):
            table.append({"n": i, "bits": symbol_to_bits(m, k),
                          "desc": f"chirp starts at shift {int(gray_decode(m))} of {M}"})
    result["symbol_table"] = table

    nplot = min(len(user_syms), MAX_PLOT_SYMBOLS if scheme != "CSS" else
                max(1, min(4, 4096 // M)))
    psyms = user_syms[:nplot]

    # ---- time-domain waveforms -----------------------------------------
    if scheme in LINEAR:
        pts = constellation(scheme, M)
        sps_pb = int(16 * math.ceil(fc_ratio + 1))
        taps, delay = pulse(pulse_kind, alpha, sps_pb)
        x = shape(pts[psyms], taps, sps_pb) / taps.max()
        t_sym = (np.arange(len(x)) - delay) / sps_pb + (0.5 if pulse_kind == "rrc" else 0)
        keep = (t_sym >= 0) & (t_sym <= nplot)
        t = t_sym[keep] * Ts
        x = x[keep]
        carrier_t = t
        s = np.real(x * np.exp(2j * math.pi * fc * carrier_t))
        fs_pb = sps_pb * Rs
        # long random stream for the spectrum and the noise level
        long_syms = rng.integers(0, M, 1500)
        xl = shape(pts[long_syms], taps, sps_pb) / taps.max()
        tl = np.arange(len(xl)) / fs_pb
        sl = np.real(xl * np.exp(2j * math.pi * fc * tl))
        baseband = {"t": t, "I": np.real(x), "Q": np.imag(x)}
    elif scheme == "FSK":
        sps_pb = int(16 * math.ceil(fc_ratio + (M - 1) * h / 2 + 1))
        fs_pb = sps_pb * Rs
        x, finst = fsk_baseband(psyms, M, h, Rs, sps_pb)
        t = np.arange(len(x)) / fs_pb
        s = np.real(x * np.exp(2j * math.pi * fc * t))
        long_syms = rng.integers(0, M, 600)
        xl, _ = fsk_baseband(long_syms, M, h, Rs, sps_pb)
        tl = np.arange(len(xl)) / fs_pb
        sl = np.real(xl * np.exp(2j * math.pi * fc * tl))
        baseband = {"t": t, "I": np.real(x), "Q": np.imag(x)}
        result["inst_freq"] = {"t": t[::4].tolist(),
                               "f": (fc + finst[::4]).tolist(),
                               "label": "Instantaneous frequency"}
    else:  # CSS: shown at complex baseband
        B = M * Rs
        os_ = 8
        fs_bb = os_ * B
        u = np.arange(nplot * M * os_) / os_              # chip time
        shifts = np.repeat(gray_decode(psyms), M * os_)
        finst = B * (np.mod(np.mod(u, M) + shifts, M) / M - 0.5)
        phase = 2 * math.pi * np.concatenate([[0.0], np.cumsum(finst)[:-1]]) / fs_bb
        x = np.exp(1j * phase)
        t = u / B
        step = max(1, len(t) // 4000)
        baseband = {"t": t[::step], "I": np.real(x)[::step], "Q": np.imag(x)[::step]}
        result["inst_freq"] = {"t": t[::step].tolist(), "f": finst[::step].tolist(),
                               "label": "Instantaneous frequency (baseband)"}
        s = None
        fs_pb = fs_bb
        xl = css_baseband(rng.integers(0, M, max(8, 20000 // M)), M)
        sl = None

    result["baseband"] = {key: np.asarray(v).tolist() for key, v in baseband.items()}
    result["symbol_period"] = Ts

    if s is not None:
        # Noise at the chosen Eb/N0, added to the real passband signal:
        # Es = P * Ts, N0 = Es / (Es/N0), real noise variance = (N0/2) * fs.
        P = float(np.mean(sl ** 2))
        n0 = P * Ts / esn0
        noisy = s + math.sqrt(n0 / 2 * fs_pb) * rng.standard_normal(len(s))
        result["passband"] = {"t": t.tolist(), "s": s.tolist(),
                              "noisy": noisy.tolist() if show_noise else None,
                              "fc": fc}
        f, pdb, lo, hi = psd_db(sl, fs_pb, nseg=2 ** int(math.ceil(math.log2(64 * sps_pb))),
                                onesided=True, fmin=0,
                                fmax=fc + 3 * max(bw_ref, 2 * Rs))
    else:
        result["passband"] = None
        f, pdb, lo, hi = psd_db(xl, M * Rs, nseg=min(len(xl), 16 * M),
                                onesided=False)
    occupied = hi - lo
    result["spectrum"] = {"f": f.tolist(), "p": pdb.tolist(),
                          "fc": fc if s is not None else 0.0,
                          "bw_ref": bw_ref, "occupied": [lo, hi],
                          "passband": s is not None}

    # ---- receiver simulation at the chosen operating point --------------
    sim_bits_target = 50000 if scheme in LINEAR else (
        12000 if scheme == "FSK" else int(min(12000, 1e6 / M * k)))
    nsym = max(500, sim_bits_target // k)
    tx, rx, extra = simulate_block(scheme, M, esn0, nsym, rng, pulse_kind,
                                   alpha, h)
    nbits = nsym * k
    bit_err = count_bit_errors(tx, rx, k)
    sym_err = int(np.sum(tx != rx))
    sim_ber, bound = _ber_or_bound(bit_err, nbits)

    if scheme in LINEAR:
        pts = constellation(scheme, M)
        smp = extra["samples"][:1500]
        result["constellation"] = {
            "ideal": [{"x": float(p.real), "y": float(p.imag),
                       "label": symbol_to_bits(i, k) if M <= 64 else ""}
                      for i, p in enumerate(pts)],
            "received": [{"x": float(v.real), "y": float(v.imag)} for v in smp],
            "errors": [{"x": float(v.real), "y": float(v.imag)}
                       for v, a, b in zip(extra["samples"][:1500], tx[:1500], rx[:1500])
                       if a != b],
            "user": [{"x": float(pts[m].real), "y": float(pts[m].imag),
                      "label": symbol_to_bits(m, k)} for m in sorted(set(user_syms.tolist()))],
            "boundaries": decision_boundaries(scheme, M),
        }
        # eye diagram of the I channel after the matched filter
        y = extra["y"]
        first = extra["first"]
        traces = []
        for kk in range(4, min(nsym - 4, 84)):
            c = first + kk * SPS_RX
            seg = y[c - SPS_RX:c + SPS_RX + 1]
            traces.append(np.real(seg).round(4).tolist())
        result["eye"] = {"x": (np.arange(-SPS_RX, SPS_RX + 1) / SPS_RX).tolist(),
                         "traces": traces,
                         "channel": "I"}
    elif scheme == "FSK":
        z = extra["z"][0]
        result["detector"] = {"title": "Correlator outputs for one received symbol",
                              "xlabel": "Tone (frequency position)",
                              "values": (z / z.max()).round(4).tolist(),
                              "sent": int(gray_decode(tx[0]))}
    else:
        spec = extra["spec"][0]
        result["detector"] = {"title": "Dechirped FFT of one received symbol",
                              "xlabel": "FFT bin (= cyclic shift)",
                              "values": (spec / spec.max()).round(4).tolist(),
                              "sent": int(gray_decode(tx[0]))}

    # ---- theory curves ---------------------------------------------------
    grid = np.arange(-4, 30.5, 0.5)
    th = theory.ber(scheme, M, grid)
    sel = th > 1e-9
    result["ber_curve"] = {
        "theory": [{"x": float(a), "y": float(b)} for a, b in zip(grid[sel], th[sel])],
        "sim": [{"x": a, "y": b} for a, b in
                monte_carlo_curve(scheme, M, round(h * 4) / 4 if scheme == "FSK" else 1.0)],
        "point": {"x": eb_db, "y": sim_ber},
        "theory_point": float(theory.ber(scheme, M, eb_db)),
    }
    if scheme == "FSK" and abs(h - round(h)) > 1e-6:
        notes.append("Tone spacing is not a whole multiple of the symbol rate, so "
                     "the tones are not orthogonal for a non-coherent receiver. "
                     "The theory curve assumes h = 1, 2, …; the simulated points "
                     "show the real (worse) result.")

    snr_bw = esn0 * Rs / bw_ref
    goodput = Rb * (1 - th) ** FRAME_BITS
    cap = bw_ref * np.log2(1 + 10 ** (grid / 10) * Rb / bw_ref)
    result["throughput"] = {
        "goodput": [{"x": float(a), "y": float(b)} for a, b in zip(grid, goodput)],
        "capacity": [{"x": float(a), "y": float(b)} for a, b in zip(grid, cap)],
        "rb": Rb,
    }

    eta = Rb / bw_ref
    req3 = theory.required_ebn0_db(scheme, M, 1e-3)
    req6 = theory.required_ebn0_db(scheme, M, 1e-6)
    shannon = theory.shannon_ebn0_limit_db(eta)
    db = lambda v: f"{10 * math.log10(v):.2f} dB"

    result["metrics"] = [
        {"label": "Bits per symbol k = log₂M", "value": str(k)},
        {"label": "Symbol rate Rs = Rb / k", "value": _si(Rs, "Bd")},
        {"label": "Bandwidth (formula)", "value": f"{_si(bw_ref, 'Hz')}  —  {bw_text}"},
        {"label": "Measured 99 % occupied bandwidth", "value": _si(occupied, "Hz")},
        {"label": "Spectral efficiency Rb / B", "value": f"{eta:.3f} bit/s/Hz"},
        {"label": "Eb/N0 (input)", "value": f"{eb_db:.2f} dB"},
        {"label": "Es/N0 = Eb/N0 + 10·log₁₀k", "value": db(esn0)},
        {"label": "SNR in bandwidth B = Es/N0 · Rs/B", "value": db(snr_bw)},
        {"label": "Theoretical BER", "value": f"{float(theory.ber(scheme, M, eb_db)):.2e}"},
        {"label": f"Simulated BER ({nbits:,} bits)", "value": _fmt_ber(sim_ber, bound)},
        {"label": "Simulated SER", "value": f"{sym_err / nsym:.2e}"},
        {"label": "Shannon capacity of B at this SNR", "value": _si(bw_ref * math.log2(1 + snr_bw), "bit/s")},
    ]
    result["reference"] = [
        {"label": "Eb/N0 needed for BER = 10⁻³", "value": f"{req3:.2f} dB"},
        {"label": "Eb/N0 needed for BER = 10⁻⁶", "value": f"{req6:.2f} dB"},
        {"label": f"Shannon limit at {eta:.2f} bit/s/Hz", "value": f"{shannon:.2f} dB"},
        {"label": "Gap to Shannon at BER 10⁻⁶", "value": f"{req6 - shannon:.2f} dB"},
    ]
    result["sample_rate"] = fs_pb
    result["carrier"] = fc
    return result


def _si(value, unit):
    value = float(value)
    for factor, prefix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(value) >= factor:
            return f"{value / factor:.3g} {prefix}{unit}"
    return f"{value:.3g} {unit}"
