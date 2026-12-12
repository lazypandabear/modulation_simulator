"""
PUP Modulation Simulator (Flask app).

GET  /              the simulator page (digital and analog tabs)
POST /api/digital   JSON in -> waveforms, spectrum, constellation, BER, metrics
POST /api/analog    JSON in -> AM / DSB-SC / SSB / FM / PM waveforms and metrics
"""
import math

import numpy as np
from flask import Flask, jsonify, render_template, request

import analog
import digital

app = Flask(__name__)


def _clean(obj):
    """Make results JSON-safe (numpy scalars, NaN/inf)."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


@app.route("/", methods=["GET", "POST"])
def index():
    return render_template("index.html", orders=digital.ORDERS)


def _api(fn):
    params = request.get_json(silent=True) or {}
    try:
        return jsonify(_clean(fn(params)))
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/digital", methods=["POST"])
def api_digital():
    return _api(digital.run)


@app.route("/api/analog", methods=["POST"])
def api_analog():
    return _api(analog.run)


@app.route("/healthz")
def healthz():
    return "ok"


if __name__ == "__main__":
    app.run(debug=True)
