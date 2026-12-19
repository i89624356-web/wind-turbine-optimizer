"""
Fixed-chord sweep (run on the Mac):  python sweep_fixed_chord.py

Same design variables as sweep.py, but the blade width (chord) is the same for every blade
length (root 0.8 m, tip 0.3 m) and the length range is wider (2-10 m). A longer blade is then a
more slender one, so efficiency has an optimum inside the range instead of at its upper end.

Writes sweep_results_fixed_chord.csv next to this file. Progress is saved as it goes; running the
script again continues where it stopped.

Options:  --workers N   number of processes (default: all cores but one)
          --test        only 3 shapes, to check that it runs
"""

import argparse
import itertools
import multiprocessing as mp
import os
import time

import pandas as pd

from airfoil import AirfoilParams
from bem import BladeDesign, find_optimal_tsr

RADII = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
THICKNESSES = [0.09, 0.12, 0.15, 0.18, 0.21]
CAMBERS = [0.0, 0.02, 0.04, 0.06, 0.08]
TWIST_ROOTS = [10.0, 15.0, 20.0, 25.0, 30.0]
WIND_SPEEDS = [4, 6, 8, 10, 12, 15, 18, 20, 25]

CHORD_ROOT, CHORD_TIP = 0.8, 0.3   # metres, the same for every blade length
TWIST_TIP, HUB_RATIO, NUM_BLADES, CAMBER_POS = 2.0, 0.1, 3, 0.4

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "sweep_results_fixed_chord.csv")
PART = OUT + ".part"
COLUMNS = ["radius_m", "thickness", "camber", "twist_root_deg", "wind_speed_ms", "optimal_tsr",
           "cp", "power_W", "torque_Nm", "thrust_N", "rpm", "ct"]


def run_shape(shape):
    R, t, m, tw_root = shape
    blade = BladeDesign(
        radius=R, hub_radius=R * HUB_RATIO, num_blades=NUM_BLADES,
        twist_root=tw_root, twist_tip=TWIST_TIP, chord_root=CHORD_ROOT, chord_tip=CHORD_TIP,
        airfoil=AirfoilParams(max_camber=m, camber_pos=CAMBER_POS if m > 0 else 0.0, thickness=t),
    )
    rows = []
    for v in WIND_SPEEDS:
        best = find_optimal_tsr(blade, wind_speed=v, n_points=30)
        rows.append([R, t, m, tw_root, v, best.tsr, best.cp, best.power, best.torque,
                     best.thrust, best.rpm, best.ct])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()

    shapes = list(itertools.product(RADII, THICKNESSES, CAMBERS, TWIST_ROOTS))
    if args.test:
        shapes = shapes[::400]
    part = PART + (".test" if args.test else "")

    done = set()
    if os.path.exists(part):
        prev = pd.read_csv(part, names=COLUMNS)
        counts = prev.groupby(COLUMNS[:4]).size()
        done = {k for k, n in counts.items() if n == len(WIND_SPEEDS)}
        prev[[k in done for k in zip(*(prev[c] for c in COLUMNS[:4]))]].to_csv(part, header=False, index=False)
    todo = [s for s in shapes if s not in done]
    print(f"{len(shapes)} shapes x {len(WIND_SPEEDS)} wind speeds = {len(shapes) * len(WIND_SPEEDS)} cases; "
          f"{len(done)} shapes already done; {args.workers} workers")

    start = time.time()
    with mp.Pool(args.workers) as pool, open(part, "a", encoding="utf-8") as f:
        for i, rows in enumerate(pool.imap_unordered(run_shape, todo), 1):
            for row in rows:
                f.write(",".join(repr(float(x)) if not isinstance(x, int) else str(x) for x in row) + "\n")
            f.flush()
            if i % 20 == 0 or i == len(todo):
                el = time.time() - start
                print(f"  {i}/{len(todo)} shapes, {el:.0f}s elapsed, ~{el / i * (len(todo) - i):.0f}s left", flush=True)

    df = pd.read_csv(part, names=COLUMNS).sort_values(COLUMNS[:5]).reset_index(drop=True)
    assert len(df) == len(shapes) * len(WIND_SPEEDS), f"expected {len(shapes) * len(WIND_SPEEDS)} rows, got {len(df)}"
    out = OUT.replace(".csv", "_test.csv") if args.test else OUT
    df.to_csv(out, index=False, encoding="utf-8")
    os.remove(part)
    print(f"\nSaved {len(df)} rows to {out}")
    print(df.groupby("radius_m")["cp"].agg(["mean", "max"]).round(4))


if __name__ == "__main__":
    main()
