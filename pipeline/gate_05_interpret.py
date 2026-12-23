"""Gate: figure source tables must match the frozen manuscript source data."""
import sys

from common import REFERENCE, RESULTS
import numpy as np
import pandas as pd

NEW = RESULTS / "figure_source_data"
OLD = REFERENCE / "manuscript_source_data"
EN_COLUMNS = ["pb_en", "matched_pb_en", "celltype_en", "joint_en", "matched_pb_composition_en", "composition_en"]
SINGLE = ["pseudocell_en", "flat_mil", "hierarchical_mil"]
strict_single = "--frozen-single-cell" in sys.argv
report = {}


def compare(name, keys, values, tolerance=1e-6):
    a, b = pd.read_csv(NEW / name), pd.read_csv(OLD / name)
    merged = a.merge(b, on=keys, suffixes=("", "_old"), validate="one_to_one")
    assert len(merged) == len(a) == len(b), (name, len(a), len(b), len(merged))
    gap = max(float((merged[v] - merged[v + "_old"]).abs().max()) for v in values)
    report[name] = gap
    assert gap < tolerance, (name, gap)


mae = pd.read_csv(NEW / "Fig2_MAE.csv").set_index("organ")
old = pd.read_csv(OLD / "Fig2_MAE.csv").set_index("organ").loc[mae.index]
report["Fig2_MAE_EN"] = float((mae[EN_COLUMNS] - old[EN_COLUMNS]).abs().max().max())
assert report["Fig2_MAE_EN"] < 1e-6
report["Fig2_MAE_single_cell_max_gap"] = float((mae[SINGLE] - old[SINGLE]).abs().max().max())
if strict_single:
    assert report["Fig2_MAE_single_cell_max_gap"] < 1e-6
compare("Fig2_contrasts.csv", ["organ", "candidate", "reference"], ["delta_mae", "simultaneous_ci_low", "simultaneous_ci_high"])
compare("Fig3_overlap.csv", ["organ", "k", "comparison_to_B"], ["shared"], .5)
compare("Fig3_scatter.csv", ["organ", "gene_id"], ["B_months", "D_months", "D_boot_months"])
compare("Fig4_fold_metrics.csv", ["organ", "repeat", "fold", "members"], ["cosine", "top20_shared"])
compare("Fig5_complete_opportunities.csv", ["organ", "cell_type", "gene_id"], ["state", "qualified_folds", "folds_in_panel"], .5)
compare("Fig6_recurrent_pathways.csv", ["organ", "cell_type", "pathway"], ["score", "member_top10_frequency"])
compare("Supp_pathway_ORA.csv.gz", ["organ", "pathway"], ["p", "q"])
compare("Supp_pathway_rank_test.csv.gz", ["organ", "pathway"], ["observed_mean_percentile", "p", "q"], 1e-3)
for key, value in report.items():
    print(f"{key}: {value:.3g}")
print("GATE 05 PASSED")
