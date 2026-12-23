"""Gate: candidates, importance, repeatability and recurrent pathways must match the reference."""
from common import ORGANS, REFERENCE, RESULTS
import numpy as np
import pandas as pd

OUT = RESULTS / "03_attribution"
new = pd.concat([pd.read_csv(OUT / f"{o}/features.csv.gz") for o in ORGANS], ignore_index=True)
old = pd.read_csv(REFERENCE / "outputs/20261119_interpretation_inventory/expression_all.csv.gz")
keys = ["organ", "cell_type", "gene_id"]
merged = new.merge(old[keys + ["importance_abs_after_repeat_average", "strict", "expanded", "panel_frequency"]], on=keys, how="right", suffixes=("", "_old"), validate="one_to_one")
assert merged.importance_abs_after_repeat_average.notna().all() and len(new) == len(old), (len(new), len(old))
gap = float((merged.importance_abs_after_repeat_average - merged.importance_abs_after_repeat_average_old).abs().max())
for label in ("strict", "expanded"):
    assert merged[label].eq(merged[label + "_old"].astype(bool)).all(), label
called = new[new.strict | new.expanded]
assert (len(called), called.gene_id.nunique(), int(called.strict.sum())) == (164, 139, 49)
repeat = pd.concat([pd.read_csv(OUT / f"{o}/repeatability.csv") for o in ORGANS])
ref = pd.read_csv(REFERENCE / "outputs/20261120_attribution_repeatability_all/folds.csv")
joined = repeat.merge(ref, on=["organ", "repeat", "fold", "members"], suffixes=("", "_old"), validate="one_to_one")
assert len(joined) == 800
repeat_gap = float(np.max(np.abs(joined[["cosine", "top20_shared"]].to_numpy() - joined[["cosine_old", "top20_shared_old"]].to_numpy())))
paths = pd.concat([pd.read_csv(OUT / f"{o}/pathways.csv.gz") for o in ORGANS], ignore_index=True)
short = paths.query("top_decile and member_top10_frequency>=0.8 and n_contributors>=2 and top1_share<=0.8")
prev = pd.read_csv(REFERENCE / "outputs/20261120_pathway_step3/recurrent_pathways.csv")
path_keys = ["organ", "cell_type", "pathway"]
assert set(map(tuple, short[path_keys].values)) == set(map(tuple, prev[path_keys].values)), "recurrent pathway set differs"
print({"max_importance_gap": gap, "max_repeatability_gap": repeat_gap, "candidates": len(called), "recurrent_pathways": len(short)})
assert gap < 1e-6 and repeat_gap < 1e-6
print("GATE 03 PASSED")
