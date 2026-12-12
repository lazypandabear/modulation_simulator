"""
Constellations, Gray mapping and hard-decision detectors for linear digital
modulation (ASK, PSK, QAM).

Conventions used across the simulator
-------------------------------------
* Every constellation is normalised to unit average symbol energy (Es = 1),
  so Es/N0 is simply 1/N0 at complex baseband.
* Symbols are integers m = 0 .. M-1 whose binary form (MSB first) is the bit
  group taken from the input stream.
* Gray coding is used on every axis / around the PSK circle, so neighbouring
  points differ in exactly one bit. That is what makes BER ~= SER / log2(M).
"""
import math

import numpy as np


def gray_encode(i):
    """Return the Gray code of integer (or integer array) i."""
    return np.bitwise_xor(i, np.right_shift(i, 1))


def gray_decode(g):
    """Inverse of gray_encode for integers or integer arrays."""
    g = np.asarray(g).copy()
    mask = np.right_shift(g, 1)
    while np.any(mask):
        g = np.bitwise_xor(g, mask)
        mask = np.right_shift(mask, 1)
    return g


def qam_shape(M):
    """Return (MI, MQ, kI, kQ) for a rectangular M-QAM grid.

    Square for even log2(M) (4, 16, 64, 256, 1024); for odd log2(M) the
    simulator uses a rectangular grid of 2^ceil(k/2) x 2^floor(k/2) points.
    """
    k = int(math.log2(M))
    kI = (k + 1) // 2
    kQ = k // 2
    return 2 ** kI, 2 ** kQ, kI, kQ


def _pam_levels(L):
    """Symmetric PAM levels -(L-1), ..., -1, +1, ..., +(L-1)."""
    return np.arange(-(L - 1), L, 2, dtype=float)


def constellation(scheme, M):
    """Return the complex constellation, indexed by symbol value (bits).

    points[m] is the point transmitted for the bit group whose integer value
    is m, with Gray labelling and unit average energy.
    """
    scheme = scheme.upper()
    m = np.arange(M)

    if scheme == "ASK":
        # Unipolar amplitude levels 0, d, 2d, ... (on-off keying when M = 2).
        idx = gray_decode(m)
        pts = idx.astype(float) + 0j
    elif scheme == "PSK":
        idx = gray_decode(m)
        offset = math.pi / 4 if M == 4 else 0.0
        pts = np.exp(1j * (2 * math.pi * idx / M + offset))
    elif scheme == "QAM":
        if M == 2:
            return constellation("PSK", 2)
        MI, MQ, kI, kQ = qam_shape(M)
        i_bits = np.right_shift(m, kQ)            # first kI bits -> I
        q_bits = np.bitwise_and(m, MQ - 1)        # last kQ bits -> Q
        i_lvl = _pam_levels(MI)[gray_decode(i_bits)]
        q_lvl = _pam_levels(MQ)[gray_decode(q_bits)]
        pts = i_lvl + 1j * q_lvl
    else:
        raise ValueError(f"{scheme} has no 2-D constellation")

    energy = np.mean(np.abs(pts) ** 2)
    return pts / math.sqrt(energy)


def detect(scheme, M, r):
    """Minimum-distance hard decision. Returns detected symbol values.

    Uses per-axis slicing (ASK/QAM) or angle slicing (PSK), which equals
    minimum-distance detection for these constellations and scales to large M.
    """
    scheme = scheme.upper()
    r = np.asarray(r)
    if scheme == "QAM" and M == 2:
        scheme = "PSK"

    if scheme == "ASK":
        pts = constellation("ASK", M)
        d = np.real(pts[gray_encode(1)]) if M > 1 else 1.0   # level spacing
        idx = np.clip(np.rint(np.real(r) / d), 0, M - 1).astype(int)
        return gray_encode(idx)

    if scheme == "PSK":
        offset = math.pi / 4 if M == 4 else 0.0
        ang = np.angle(r) - offset
        idx = np.mod(np.rint(ang / (2 * math.pi / M)), M).astype(int)
        return gray_encode(idx)

    if scheme == "QAM":
        MI, MQ, kI, kQ = qam_shape(M)
        scale = math.sqrt(np.mean(np.abs(
            _pam_levels(MI)[:, None] + 1j * _pam_levels(MQ)[None, :]) ** 2))
        x = np.real(r) * scale
        y = np.imag(r) * scale
        i_idx = np.clip(np.rint((x + (MI - 1)) / 2), 0, MI - 1).astype(int)
        q_idx = np.clip(np.rint((y + (MQ - 1)) / 2), 0, MQ - 1).astype(int)
        return np.left_shift(gray_encode(i_idx), kQ) | gray_encode(q_idx)

    raise ValueError(f"No coherent detector for {scheme}")


def decision_boundaries(scheme, M):
    """Line segments (for plotting) that separate the decision regions."""
    scheme = scheme.upper()
    lines = []
    if scheme == "QAM" and M == 2:
        scheme = "PSK"
    if scheme == "ASK":
        pts = np.sort(np.real(constellation("ASK", M)))
        for a, b in zip(pts[:-1], pts[1:]):
            x = (a + b) / 2
            lines.append([[x, -1.0], [x, 1.0]])
    elif scheme == "PSK":
        offset = math.pi / 4 if M == 4 else 0.0
        R = 1.6
        for i in range(M):
            th = offset + (2 * i + 1) * math.pi / M
            lines.append([[0.0, 0.0], [R * math.cos(th), R * math.sin(th)]])
    elif scheme == "QAM":
        MI, MQ, _, _ = qam_shape(M)
        lv = _pam_levels(MI)[:, None] + 1j * _pam_levels(MQ)[None, :]
        scale = math.sqrt(np.mean(np.abs(lv) ** 2))
        xmax = MI / scale
        ymax = MQ / scale
        for k in range(1, MI):
            x = (-MI + 2 * k) / scale
            lines.append([[x, -ymax], [x, ymax]])
        for k in range(1, MQ):
            y = (-MQ + 2 * k) / scale
            lines.append([[-xmax, y], [xmax, y]])
    return lines


def bits_to_symbols(bits, k):
    """Split a '0101..' string into integer symbol values of k bits each."""
    return [int(bits[i:i + k], 2) for i in range(0, len(bits), k)]


def symbol_to_bits(m, k):
    return format(int(m), f"0{k}b")


def count_bit_errors(tx, rx, k):
    """Number of differing bits between two symbol-value arrays."""
    x = np.bitwise_xor(np.asarray(tx), np.asarray(rx)).astype(np.int64)
    errors = 0
    for b in range(k):
        errors += int(np.sum(np.right_shift(x, b) & 1))
    return errors
