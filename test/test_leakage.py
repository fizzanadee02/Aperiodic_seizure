import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from analyze import detection_table as detection_check  # noqa: E402
from liu_check import report  # noqa: E402


def synthetic(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for pid, generalises in [("pA", True), ("pB", True), ("pC", False), ("pD", False), ("pE", False)]:
        for s in range(1, 6):
            centre = rng.normal(0, 1, 4)                     # each seizure sits at its own place in feature space
            # real effect: the same large ictal shift in every seizure; leaky: a random shift per seizure
            shift = np.array([3.0, 3.0, 2.0, 2.0]) if generalises else rng.normal(0, 1.5, 4)
            for lab, base in [("preictal", centre), ("ictal", centre + shift)]:
                x = base.copy()
                for t in range(8):                             # autocorrelated windows within the seizure
                    x = 0.8 * x + 0.2 * base + rng.normal(0, 0.15, 4)
                    rows.append(dict(patient=pid, file=f"{pid}_{s}.edf", seizure=1, label=lab,
                                     t0=t * 10 + (0 if lab == "preictal" else 1000),
                                     exponent=x[0], exponent_wide=x[1], offset=x[2], offset_wide=x[3]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t = detection_check(synthetic())
    report(t)
    both = t[t.features == "exponent + offset"].set_index(["patient", "classifier"])
    leaky = both.loc[["pC", "pD", "pE"]].xs("3-NN", level="classifier")
    real = both.loc[["pA", "pB"]]
    assert (leaky.random_10fold > 0.9).all(), "3-NN random folds should look accurate on leaky patients"
    assert (leaky.leave_one_seizure_out < 0.7).all(), "leave-one-seizure-out should be near chance on leaky patients"
    assert (real.leave_one_seizure_out > 0.8).all(), "leave-one-seizure-out should stay high when the effect is real"
    print("\nPASS")
