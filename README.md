# PUP Modulation Simulator

An interactive teaching tool for analog and digital modulation, built with
Python (Flask, NumPy, SciPy) and Chart.js. Every waveform is computed from the
modulation equations, and every error rate is measured by sending random data
through a simulated transmitter, AWGN channel and receiver, then compared with
the textbook formula.

Created by Engr. Dennis A. Garcia.

## What students can explore

### Digital modulation (ASK, PSK, QAM, FSK, CSS/LoRa)

| View | What it shows |
| --- | --- |
| Bits → symbols table | Gray-coded mapping of the entered bit stream to constellation points, tones or chirp shifts |
| Baseband I(t), Q(t) | The two message signals before the carrier, with rectangular or root-raised-cosine pulses |
| Modulated carrier s(t) | `s(t) = I(t)cos(2πfc t) − Q(t)sin(2πfc t)` (continuous-phase for FSK), clean and with channel noise |
| Power spectrum | Welch PSD, measured 99 % bandwidth and the formula bandwidth ((1 + α)Rs, Carson-style for FSK, 2^SF·Rs for CSS) |
| Constellation | Matched-filter samples at the chosen Eb/N0, decision boundaries, symbol errors and bit labels |
| Detector view (FSK, CSS) | Correlator outputs / dechirped FFT, because orthogonal schemes have no I/Q constellation |
| Eye diagram | Matched-filter output: ISI-free with RRC at both ends, closing as noise rises |
| BER vs Eb/N0 | Exact or standard textbook curve plus Monte Carlo points and the current operating point |
| Throughput vs Eb/N0 | Frame goodput `Rb·(1 − BER)^12000` against the Shannon capacity of the occupied bandwidth |
| Reference values | Eb/N0 needed for BER 10⁻³ and 10⁻⁶, the Shannon limit for the spectral efficiency, and the gap |

Controls: modulation order (or LoRa spreading factor), bit rate, Eb/N0,
pulse shape and roll-off α, carrier-to-symbol-rate ratio, FSK tone spacing h,
and the data stream.

### Analog modulation (AM, DSB-SC, SSB, FM, PM)

* Message: sine, two tones, band-limited square or triangle wave.
* Controls: message and carrier frequency, AM index μ (including
  overmodulation), FM peak deviation Δf, PM phase deviation β, receiver phase
  error for coherent detection, and channel noise at a reference SNR
  γ = Sᵢ/(N₀W).
* Views: message, modulated signal with its envelope, amplitude spectrum with
  theoretical line amplitudes (sidebands at fc ± fm, Bessel |Jₙ(β)| for FM/PM)
  and the transmission/Carson bandwidth, and the demodulator output
  (envelope detector, coherent detector, frequency discriminator, phase
  detector) next to the original message.
* Metrics: bandwidth, sample rate against the Nyquist rate, AM power
  efficiency and envelope distortion, β and the share of power inside Carson's
  bandwidth, measured output SNR against the textbook value, and the FM
  threshold warning.

## Models and formulas

* Constellations are normalised to Es = 1 and Gray-coded. ASK uses unipolar
  levels 0, d, …, (M − 1)d (on-off keying for M = 2). QAM is square for even
  log₂M and rectangular (2^⌈k/2⌉ × 2^⌊k/2⌋) for odd log₂M.
* Theory (`ber.py`): exact M-PSK SER (Craig's integral), exact
  rectangular-QAM and unipolar-ASK SER, exact non-coherent orthogonal SER for
  FSK and CSS (numerical integral); BER = SER/log₂M for Gray-coded linear
  schemes (exact for BPSK/QPSK) and BER = SER·(M/2)/(M − 1) for orthogonal
  schemes.
* FSK: continuous-phase, tone spacing h·Rs, non-coherent correlator receiver.
  The theory curve assumes h = 1, 2, …; for other values the simulated points
  show the real loss.
* CSS: LoRa-style cyclic-shifted up-chirps over B = 2^SF·Rs, dechirp + FFT
  receiver. Es/N0 = SNR·2^SF, which is why LoRa works below the noise floor.
* The Monte Carlo points on the BER chart are pre-computed by
  `tools/precompute_ber.py` into `data/ber_monte_carlo.json` (200 000 bits per
  point for linear schemes), so the small web server does not simulate them on
  every request. The operating-point BER is simulated live.

## Project files

| File | Purpose |
| --- | --- |
| `sims.py` | Flask app: page at `/`, JSON APIs at `/api/digital` and `/api/analog` |
| `digital.py` | Digital transmitter, channel and receiver simulation |
| `analog.py` | Analog modulators, receivers, spectra and metrics |
| `modulation.py` | Constellations, Gray mapping, detectors, decision boundaries |
| `ber.py` | Theoretical error-rate formulas and the Shannon limit |
| `templates/index.html` | User interface (Bootstrap + Chart.js) |
| `tests/test_physics.py` | Checks against textbook results |
| `tools/precompute_ber.py` | Regenerates `data/ber_monte_carlo.json` |

## Running

```bash
pip install -r requirements.txt
python sims.py            # http://localhost:5000
```

With Docker:

```bash
docker build -t modulation-simulator .
docker run -p 5000:5000 modulation-simulator
```

## Tests

```bash
pip install pytest
python -m pytest -q
```

The tests check, among other things: Gray neighbours differ by one bit; RRC
matched filtering is ISI-free; simulated BER matches theory for BPSK, QPSK,
8-PSK, 16/32/64-QAM, 2/4-ASK, 2/4-FSK and CSS; AM sidebands sit at fc ± fm with
amplitude μAc/2; FM line amplitudes equal |Jₙ(β)| (including the carrier null at
β = 2.405); Carson's bandwidth holds more than 98 % of FM power; demodulators
recover the message; and measured output SNR is within 2 dB of the textbook
value for DSB, AM and FM.

## License

GNU GENERAL PUBLIC LICENSE Version 3. This project is provided "as is" without
any warranty.
