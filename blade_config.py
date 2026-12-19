"""Which simulation dataset the site uses, and the blade-width (chord) rule that goes with it.

If the fixed-chord sweep (made by sweep_fixed_chord.py) is present it is used; otherwise the
original sweep, where the chord grows in proportion to the blade length.
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
FIXED_CSV = os.path.join(HERE, "sweep_results_fixed_chord.csv")
FIXED_CHORD = os.path.exists(FIXED_CSV)
CSV_PATH = FIXED_CSV if FIXED_CHORD else os.path.join(HERE, "sweep_results.csv")

CHORD_ROOT, CHORD_TIP = 0.8, 0.3   # metres (at 5 m blade length when the chord is scaled)
TWIST_TIP = 2.0                    # degrees
HUB_RATIO = 0.1
NUM_BLADES = 3


def chords(radius):
    """(root chord, tip chord) in metres for a blade of this length."""
    if FIXED_CHORD:
        return CHORD_ROOT, CHORD_TIP
    return CHORD_ROOT * radius / 5.0, CHORD_TIP * radius / 5.0
