"""Pre-compute the Monte Carlo BER points shown on the BER chart.

Run from the repository root:  python tools/precompute_ber.py
Writes data/ber_monte_carlo.json. The web app reads this file so a request
does not have to simulate millions of bits on a small server.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import digital  # noqa: E402

table = {}
start = time.time()
for scheme, orders in digital.ORDERS.items():
    for M in orders:
        hs = digital.FSK_H_VALUES if scheme == "FSK" else [1.0]
        for h in hs:
            key = digital._mc_key(scheme, M, h)
            table[key] = digital.compute_monte_carlo_curve(scheme, M, h)
            print(f"{key:14s} {len(table[key]):2d} points  ({time.time() - start:.0f} s)", flush=True)

os.makedirs(os.path.dirname(digital.MC_FILE), exist_ok=True)
with open(digital.MC_FILE, "w") as fh:
    json.dump(table, fh, separators=(",", ":"))
print("wrote", digital.MC_FILE)
