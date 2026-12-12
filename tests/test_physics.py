"""Checks that the simulator reproduces textbook results.

Run with:  python -m pytest -q
"""
import math
import os
import sys

import numpy as np
import pytest
from scipy.special import jv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analog  # noqa: E402
import ber  # noqa: E402
import digital  # noqa: E402
from modulation import constellation, count_bit_errors, detect, gray_encode  # noqa: E402


# --------------------------------------------------------------- mapping
@pytest.mark.parametrize("scheme,M", [("PSK", 8), ("PSK", 16), ("QAM", 16),
                                      ("QAM", 64), ("QAM", 32), ("ASK", 8)])
def test_gray_neighbours_differ_by_one_bit(scheme, M):
    pts = constellation(scheme, M)
    d = np.abs(pts[:, None] - pts[None, :])
    dmin = np.min(d[d > 1e-9])
    for a in range(M):
        for b in range(M):
            if a != b and abs(d[a, b] - dmin) < 1e-6:
                assert bin(a ^ b).count("1") == 1


@pytest.mark.parametrize("scheme,M", [("ASK", 4), ("PSK", 8), ("QAM", 16),
                                      ("QAM", 128), ("QAM", 1024)])
def test_unit_energy_and_noiseless_detection(scheme, M):
    pts = constellation(scheme, M)
    assert np.mean(np.abs(pts) ** 2) == pytest.approx(1.0)
    assert np.array_equal(detect(scheme, M, pts), np.arange(M))


def test_rrc_matched_filter_is_isi_free():
    rng = np.random.default_rng(0)
    pts = constellation("QAM", 16)
    tx = rng.integers(0, 16, 400)
    taps, _ = digital.pulse("rrc", 0.35, digital.SPS_RX)
    y = np.convolve(digital.shape(pts[tx], taps, digital.SPS_RX), taps[::-1])
    first = len(taps) - 1
    samples = y[first:first + 400 * digital.SPS_RX:digital.SPS_RX]
    # ignore the filter transients at both ends; residual ISI comes only
    # from truncating the RRC filter and must be far below the noise
    err = samples[20:-20] - pts[tx][20:-20]
    assert math.sqrt(np.mean(np.abs(err) ** 2)) < 0.01


# --------------------------------------------------------------- theory
def test_known_ber_values():
    # BPSK at Eb/N0 = 9.6 dB gives ~1e-5
    assert float(ber.ber("PSK", 2, 9.59)) == pytest.approx(1e-5, rel=0.05)
    # Binary non-coherent FSK: 0.5 exp(-Eb/2N0)
    g = 10 ** (12 / 10)
    assert float(ber.ber("FSK", 2, 12)) == pytest.approx(0.5 * math.exp(-g / 2), rel=1e-6)
    # QPSK has the same BER as BPSK per bit
    assert float(ber.ber("PSK", 4, 7)) == pytest.approx(float(ber.ber("PSK", 2, 7)))
    # 16-QAM needs ~ 10.5 dB for 1e-3... (Proakis): check order of magnitude
    assert 9.5 < ber.required_ebn0_db("QAM", 16, 1e-3) < 11.0


def test_noncoherent_orthogonal_matches_closed_form():
    # exact alternating-sum SER for small M
    for M in (2, 4, 8):
        for gs in (2.0, 8.0, 20.0):
            exact = sum((-1) ** (n + 1) * math.comb(M - 1, n) / (n + 1)
                        * math.exp(-n * gs / (n + 1)) for n in range(1, M))
            assert float(ber.ser_noncoherent_orthogonal(gs, M)) == pytest.approx(exact, rel=1e-5)


def test_shannon_limit_tends_to_minus_1_59_db():
    assert ber.shannon_ebn0_limit_db(1e-4) == pytest.approx(-1.59, abs=0.01)


# --------------------------------------------------------------- Monte Carlo vs theory
@pytest.mark.parametrize("scheme,M,eb_db,h", [
    ("PSK", 2, 6, 1), ("PSK", 4, 6, 1), ("PSK", 8, 10, 1), ("QAM", 16, 10, 1),
    ("QAM", 64, 14, 1), ("QAM", 32, 12, 1), ("ASK", 2, 10, 1), ("ASK", 4, 14, 1),
    ("FSK", 2, 10, 1), ("FSK", 4, 8, 1), ("CSS", 128, 2, 1),
])
def test_simulated_ber_matches_theory(scheme, M, eb_db, h):
    rng = np.random.default_rng(7)
    k = int(math.log2(M))
    nsym = 300000 // k if scheme in digital.LINEAR else (150000 if scheme == "FSK" else 4000)
    esn0 = 10 ** (eb_db / 10) * k
    tx, rx, _ = digital.simulate_block(scheme, M, esn0, nsym, rng, "rrc", 0.35, h)
    sim = count_bit_errors(tx, rx, k) / (nsym * k)
    th = float(ber.ber(scheme, M, eb_db))
    assert sim == pytest.approx(th, rel=0.2), (sim, th)


def test_rect_pulses_give_same_ber_as_rrc():
    rng = np.random.default_rng(3)
    esn0 = 10 ** (7 / 10) * 2
    tx, rx, _ = digital.simulate_block("PSK", 4, esn0, 100000, rng, "rect")
    sim = count_bit_errors(tx, rx, 2) / 200000
    assert sim == pytest.approx(float(ber.ber("PSK", 4, 7)), rel=0.15)


# --------------------------------------------------------------- bandwidth
def test_rrc_occupied_bandwidth_close_to_formula():
    r = digital.run({"scheme": "QAM", "order": 16, "bit_rate_mbps": 4,
                     "pulse": "rrc", "alpha": 0.5, "ebn0_db": 20})
    lo, hi = r["spectrum"]["occupied"]
    Rs = 1e6
    # (1 + alpha) Rs is the absolute bandwidth; 99 % of the power fits
    # inside it, between Rs (Nyquist minimum) and 1.5 Rs.
    assert Rs < (hi - lo) <= 1.5 * Rs
    assert (lo + hi) / 2 == pytest.approx(r["carrier"], rel=0.02)


def test_css_bandwidth_is_two_to_the_sf_times_rs():
    r = digital.run({"scheme": "CSS", "order": 128, "bit_rate_mbps": 0.7})
    lo, hi = r["spectrum"]["occupied"]
    assert (hi - lo) == pytest.approx(128 * 0.1e6, rel=0.05)


def test_linear_waveform_is_iq_modulation():
    """s(t) must equal I cos(wc t) - Q sin(wc t) at every sample."""
    r = digital.run({"scheme": "QAM", "order": 16, "pulse": "rect", "bits": "0001101111000110",
                     "fc_ratio": 3})
    t = np.array(r["passband"]["t"])
    s = np.array(r["passband"]["s"])
    I = np.array(r["baseband"]["I"])
    Q = np.array(r["baseband"]["Q"])
    wc = 2 * math.pi * r["passband"]["fc"]
    assert np.allclose(s, I * np.cos(wc * t) - Q * np.sin(wc * t), atol=1e-9)
    # 1024-QAM used to alias to a constant; carrier must oscillate now
    r = digital.run({"scheme": "QAM", "order": 1024, "bits": "1011001110"})
    s = np.array(r["passband"]["s"])
    assert np.std(s) > 0.1 and np.sum(np.diff(np.sign(s)) != 0) > 4


def test_ask_levels_are_distinct():
    r = digital.run({"scheme": "ASK", "order": 4, "pulse": "rect", "bits": "00011110"})
    amps = sorted({row["I"] for row in r["symbol_table"]})
    assert len(amps) == 4


# --------------------------------------------------------------- analog
def _lines(res):
    f = np.array(res["spectrum"]["f"])
    a = np.array(res["spectrum"]["a"])
    return f, a


def _amp_at(f, a, freq):
    return a[np.argmin(np.abs(f - freq))]


def test_am_sidebands_at_fc_plus_minus_fm():
    res = analog.run({"type": "AM", "fm_hz": 1000, "fc_hz": 20000, "mu": 0.6})
    f, a = _lines(res)
    assert _amp_at(f, a, 20000) == pytest.approx(1.0, rel=1e-6)
    assert _amp_at(f, a, 19000) == pytest.approx(0.3, rel=1e-6)
    assert _amp_at(f, a, 21000) == pytest.approx(0.3, rel=1e-6)
    others = a[(np.abs(f - 20000) > 10) & (np.abs(np.abs(f - 20000) - 1000) > 10)]
    assert np.max(others) < 1e-9


def test_dsb_has_no_carrier_and_ssb_one_sideband():
    f, a = _lines(analog.run({"type": "DSB", "fm_hz": 1000, "fc_hz": 20000}))
    assert _amp_at(f, a, 20000) < 1e-9 and _amp_at(f, a, 21000) == pytest.approx(0.5)
    f, a = _lines(analog.run({"type": "SSB", "fm_hz": 1000, "fc_hz": 20000}))
    assert _amp_at(f, a, 21000) == pytest.approx(1.0) and _amp_at(f, a, 19000) < 1e-9


@pytest.mark.parametrize("beta", [0.5, 2.405, 5.0])
def test_fm_lines_follow_bessel_functions(beta):
    fm = 1000
    res = analog.run({"type": "FM", "fm_hz": fm, "fc_hz": 30000, "freq_dev_hz": beta * fm})
    f, a = _lines(res)
    for n in range(-6, 7):
        if not f[0] <= 30000 + n * fm <= f[-1]:
            continue
        assert _amp_at(f, a, 30000 + n * fm) == pytest.approx(abs(jv(n, beta)), abs=1e-6)


def test_fm_carson_bandwidth_holds_about_98_percent_of_power():
    fm, dev = 1000, 5000
    res = analog.run({"type": "FM", "fm_hz": fm, "fc_hz": 40000, "freq_dev_hz": dev})
    f, a = _lines(res)
    pw = a ** 2 / 2
    inside = np.abs(f - 40000) <= dev + fm + 1e-6
    assert np.sum(pw[inside]) / np.sum(pw) > 0.98
    assert res["spectrum"]["band"] == [40000 - 6000, 40000 + 6000]


def test_demodulators_recover_message_without_noise():
    for p in ({"type": "AM", "mu": 0.8}, {"type": "DSB"}, {"type": "SSB"},
              {"type": "FM", "freq_dev_hz": 4000}, {"type": "PM", "beta_pm": 1.5}):
        res = analog.run(dict(p, fm_hz=1000, fc_hz=20000, message="two_tone"))
        y = np.array(res["time"]["y"])
        m = np.array(res["time"]["m"])
        assert np.max(np.abs(y - m)) < 0.02, p


def test_am_overmodulation_distorts_envelope_detector():
    ok = analog.run({"type": "AM", "mu": 0.9, "fm_hz": 1000, "fc_hz": 20000})
    bad = analog.run({"type": "AM", "mu": 1.5, "fm_hz": 1000, "fc_hz": 20000})
    y = np.array(bad["time"]["y"])
    m = np.array(bad["time"]["m"])
    assert np.max(np.abs(y - m)) > 0.2
    assert np.max(np.abs(np.array(ok["time"]["y"]) - np.array(ok["time"]["m"]))) < 0.02


def test_dsb_phase_error_scales_output_by_cos():
    res = analog.run({"type": "DSB", "fm_hz": 1000, "fc_hz": 20000, "phase_err_deg": 60})
    y = np.array(res["time"]["y"])
    m = np.array(res["time"]["m"])
    assert np.max(np.abs(y - 0.5 * m)) < 0.01


@pytest.mark.parametrize("kind,extra", [("DSB", {}), ("FM", {"freq_dev_hz": 5000}),
                                        ("AM", {"mu": 1.0})])
def test_output_snr_close_to_textbook(kind, extra):
    res = analog.run(dict(extra, type=kind, fm_hz=1000, fc_hz=30000, noise=True, snr_db=30))
    vals = {m["label"]: m["value"] for m in res["metrics"]}
    measured = float(vals["Measured output SNR (noise + distortion)"].split()[0])
    textbook = float(vals["Textbook output SNR (above threshold)"].split()[0])
    assert measured == pytest.approx(textbook, abs=2.0)


# --------------------------------------------------------------- web app
def test_api_endpoints():
    import sims
    client = sims.app.test_client()
    assert client.get("/").status_code == 200
    r = client.post("/api/digital", json={"scheme": "PSK", "order": 8, "ebn0_db": 12})
    assert r.status_code == 200 and "metrics" in r.get_json()
    r = client.post("/api/analog", json={"type": "FM", "freq_dev_hz": 3000})
    assert r.status_code == 200 and "spectrum" in r.get_json()
    r = client.post("/api/digital", json={"scheme": "QAM", "bits": "01x1"})
    assert r.status_code == 400
