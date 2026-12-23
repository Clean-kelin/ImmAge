"""Stage 19: paired MAE contrast of the explanation model CTC against the prediction model TG (Fig. 2d)."""
import importlib

from common import ORGANS, RESULTS
import numpy as np
import pandas as pd

stage5 = importlib.import_module("05_interpret")
OUT = RESULTS / "figure_source_data" / "Fig2d_CTC_vs_TG.csv"

data = pd.read_csv(RESULTS / "05_interpret/predictions.csv.gz", dtype={"mouse_id": str})
data["ae"] = (data.predicted_age - data.true_age).abs()
meta = data.drop_duplicates("mouse_id").set_index("mouse_id").true_age.sort_index()
indices = stage5.sample_indices(meta.to_numpy(), 10000, 1102, True)
wide = data.groupby(["mouse_id", "organ", "model"]).ae.mean().unstack(["organ", "model"]).loc[meta.index]
diff = np.column_stack([wide[(o, "joint_en")] - wide[(o, "matched_pb_en")] for o in ORGANS])
table = pd.DataFrame({"organ": ORGANS, "candidate": "joint_en", "reference": "matched_pb_en"})
for key, value in stage5.interval_family(diff, indices).items():
    table[key] = value
table.to_csv(OUT, index=False)
print(table.round(3).to_string(index=False))
