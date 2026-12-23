"""Gate: refitted elastic-net predictions must match the frozen reference."""
from common import ORGANS, REFERENCE, RESULTS
import pandas as pd

TOLERANCE = 1e-6
new = pd.concat([pd.read_csv(RESULTS / f"02_models/{o}/predictions.csv", dtype={"mouse_id": str}) for o in ORGANS])
sources = [("20261118_seven_model_comparison/predictions.csv", ["pb_en", "celltype_en", "joint_en", "composition_en"]),
           ("20261119_matched_panel_pb/predictions.csv", ["matched_pb_en"]),
           ("20261119_matched_pb_composition/predictions.csv", ["matched_pb_composition_en"])]
keys = ["organ", "model", "repeat", "outer_fold", "mouse_id"]
worst = {}
for path, models in sources:
    old = pd.read_csv(REFERENCE / "outputs" / path, dtype={"mouse_id": str})
    old = old[old.model.isin(models)]
    merged = new[new.model.isin(models)].merge(old[keys + ["predicted_age"]], on=keys, suffixes=("", "_old"), validate="one_to_one")
    assert len(merged) == 1600 * len(models), (path, len(merged))
    for model, group in merged.groupby("model"):
        worst[model] = float((group.predicted_age - group.predicted_age_old).abs().max())
print(worst)
assert max(worst.values()) < TOLERANCE, worst
print("GATE 02 PASSED: 9,600 elastic-net predictions match")
