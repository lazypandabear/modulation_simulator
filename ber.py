"""
Theoretical error-rate formulas over an AWGN channel.

All functions take gamma_s = Es/N0 (linear, energy per symbol over the noise
spectral density) unless the name says otherwise. Eb/N0 = Es/N0 / log2(M).

References: Proakis & Salehi, "Digital Communications", 5th ed., ch. 4;
Simon & Alouini, "Digital Communication over Fading Channels" (Craig's form
of the M-PSK symbol error probability).
"""
import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import erfc, i0e

from modulation import qam_shape


def qfunc(x):
    """Gaussian tail probability Q(x) = 0.5 erfc(x / sqrt(2))."""
    return 0.5 * erfc(np.asarray(x) / math.sqrt(2))


def ser_ask(gs, M):
    """Unipolar M-ASK (on-off keying for M = 2), coherent detection.

    Levels 0, d, ..., (M-1)d -> average Es = d^2 (M-1)(2M-1)/6.
    SER = 2(M-1)/M * Q( sqrt(3 Es/N0 / ((M-1)(2M-1))) ).
    """
    return 2 * (M - 1) / M * qfunc(np.sqrt(3 * gs / ((M - 1) * (2 * M - 1))))


def ser_psk(gs, M):
    """Exact M-PSK symbol error probability (Craig's integral)."""
    if M == 2:
        return qfunc(np.sqrt(2 * gs))
    s2 = math.sin(math.pi / M) ** 2

    def one(g):
        f = lambda th: math.exp(-g * s2 / math.sin(th) ** 2)
        val, _ = quad(f, 1e-12, (M - 1) * math.pi / M, limit=200)
        return val / math.pi

    return np.vectorize(one)(gs)


def ser_qam(gs, M):
    """Rectangular (square when log2 M is even) M-QAM with Gray coding.

    Each axis is an independent L-PAM. With level spacing d,
    Es = d^2 [(MI^2 - 1) + (MQ^2 - 1)] / 12 and an axis error is
    2(1 - 1/L) Q(d / sqrt(2 N0)).
    """
    if M == 2:
        return ser_psk(gs, 2)
    MI, MQ, _, _ = qam_shape(M)
    arg = np.sqrt(6 * gs / ((MI ** 2 - 1) + (MQ ** 2 - 1)))
    pi = 2 * (1 - 1 / MI) * qfunc(arg)
    pq = 2 * (1 - 1 / MQ) * qfunc(arg) if MQ > 1 else 0.0
    return 1 - (1 - pi) * (1 - pq)


def ser_noncoherent_orthogonal(gs, M):
    """Exact SER of M orthogonal signals with non-coherent (envelope)
    detection: M-FSK with tone spacing a multiple of the symbol rate, and
    LoRa-style chirp spread spectrum (dechirp + FFT).

    SER = int_0^inf r exp(-(r^2 + a^2)/2) I0(a r) {1 - [1 - exp(-r^2/2)]^(M-1)} dr,
    a = sqrt(2 Es/N0). For M = 2 this reduces to 0.5 exp(-Es/(2 N0)).
    """
    def one(g):
        a = math.sqrt(2 * g)

        def f(r):
            # Rician pdf of the correct branch times P(some wrong branch wins)
            if r <= 0:
                return 0.0
            pdf = r * i0e(a * r) * math.exp(-0.5 * (r - a) ** 2)
            p_wrong = -math.expm1((M - 1) * math.log1p(-math.exp(-0.5 * r * r)))
            return pdf * p_wrong

        lo, hi = max(0.0, a - 12.0), a + 12.0
        val, _ = quad(f, lo, hi, points=[a] if a > lo else None, limit=400,
                      epsabs=0, epsrel=1e-8)
        return min(max(val, 0.0), 1 - 1 / M)

    return np.vectorize(one)(gs)


def ser(scheme, M, gs):
    scheme = scheme.upper()
    if scheme == "ASK":
        return ser_ask(gs, M)
    if scheme == "PSK":
        return ser_psk(gs, M)
    if scheme == "QAM":
        return ser_qam(gs, M)
    if scheme in ("FSK", "CSS"):
        return ser_noncoherent_orthogonal(gs, M)
    raise ValueError(scheme)


def ber(scheme, M, ebn0_db):
    """Bit error rate versus Eb/N0 in dB.

    * BPSK / QPSK / 4-QAM: exact, Q(sqrt(2 Eb/N0)).
    * Orthogonal (FSK, CSS): exact, BER = SER * (M/2)/(M-1).
    * Other Gray-coded linear schemes: BER ~= SER / log2(M), which is the
      standard approximation and is tight once BER < ~1e-2.
    """
    scheme = scheme.upper()
    k = int(math.log2(M))
    ebn0 = 10 ** (np.asarray(ebn0_db, dtype=float) / 10)
    gs = ebn0 * k
    if (scheme == "PSK" and M in (2, 4)) or (scheme == "QAM" and M in (2, 4)):
        out = qfunc(np.sqrt(2 * ebn0))
    elif scheme in ("FSK", "CSS"):
        out = ser(scheme, M, gs) * (M / 2) / (M - 1)
    else:
        out = ser(scheme, M, gs) / k
    return np.minimum(out, 0.5)


def required_ebn0_db(scheme, M, target_ber):
    """Eb/N0 (dB) at which the theoretical BER equals target_ber."""
    f = lambda x: math.log10(max(float(ber(scheme, M, x)), 1e-300)) - math.log10(target_ber)
    lo, hi = -10.0, 70.0
    if f(lo) < 0:
        return lo
    return brentq(f, lo, hi, xtol=1e-3)


def shannon_ebn0_limit_db(spectral_efficiency):
    """Minimum Eb/N0 for error-free transmission at eta bit/s/Hz:
    Eb/N0 >= (2^eta - 1) / eta  (tends to -1.59 dB as eta -> 0)."""
    eta = spectral_efficiency
    return 10 * math.log10((2 ** eta - 1) / eta)
