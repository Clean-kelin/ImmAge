"""Gate: rebuilt pseudobulk matrices and folds must equal the frozen reference exactly."""
from common import ARTIFACTS, ORGANS, REFERENCE, folds
import numpy as np
import pandas as pd

failures = []
for organ in ORGANS:
    with np.load(ARTIFACTS / f"pseudobulk/{organ}.npz") as new, np.load(REFERENCE / f"artifacts/pseudobulk/{organ}.npz") as old:
        for key in old.files:
            if not np.array_equal(new[key], old[key]):
                failures.append((organ, key))
    print(organ, "checked", flush=True)
for organ in ORGANS:
    if not np.array_equal(np.load(ARTIFACTS / f"qc/{organ}_kept_rows.npy"), np.load(REFERENCE / f"artifacts/qc/{organ}_kept_rows.npy")):
        failures.append((organ, "qc_rows"))
keys = ["mouse_id", "organ"]
new_master = pd.read_csv(ARTIFACTS / "tables/mouse_organ_master.csv", dtype={"mouse_id": str}).sort_values(keys).reset_index(drop=True)
old_master = pd.read_csv(REFERENCE / "artifacts/tables/mouse_organ_master.csv", dtype={"mouse_id": str})
old_master = old_master[old_master.organ.isin(ORGANS)].sort_values(keys).reset_index(drop=True)
pd.testing.assert_frame_equal(new_master, old_master, check_dtype=False)
old = pd.read_csv(REFERENCE / "artifacts/cv/folds_mouse_level.csv", dtype={"mouse_id": str})
pd.testing.assert_frame_equal(folds(), old, check_dtype=False)
assert not failures, failures
print("GATE 01 PASSED: pseudobulk and folds identical")
