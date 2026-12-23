"""Gate: compare follow-up experiment outputs with the results reported in the manuscript."""
import json

from common import REFERENCE, RESULTS
import numpy as np
import pandas as pd

OLD = REFERENCE / "new_results"
CHECKS = [("01_bridge_retuned/summary.csv", ["k", "contrast", "organ"]),
          ("02_permutation_summary/summary.csv", ["statistic"]),
          ("02_permutation_summary/permutation_null.csv", ["perm"]),
          ("03_sharing_null/randomization_summary.csv", ["statistic"]),
          ("04_independent_halves/overlap_all_organs.csv", ["organ", "seed", "method"]),
          ("05_regressors/summary.csv", ["model", "organ"]),
          ("05_regressors_extended/summary.csv", ["model", "organ"]),
          ("07_human_t_subsets/results.csv", ["cohort", "gene", "analysis", "subset"]),
          ("07b_human_expanded/cohort_results.csv", ["cohort", "lineage", "human_id"]),
          ("07c_human_low_detection/cohort_results.csv", ["cohort", "lineage", "human_id"]),
          ("08_tms/layer1_clock.csv", ["organ", "platform", "analysis"]),
          ("08_tms/layer2_summary.csv", ["n_candidates"]),
          ("08_tms/layer2_candidates.csv", ["organ", "cell_type", "gene_id"])]
# The matched-gene null of the TMS concordance test bins genes by floating-point statistics. Different BLAS builds can move a
# gene across a bin edge, which changes the random null slightly (observed values and P are unaffected). Allow 0.01 there.
TOLERANCE = {"08_tms/layer2_summary.csv": 0.01}
report, failed = {}, []
for name, keys in CHECKS:
    a, b = pd.read_csv(RESULTS / name), pd.read_csv(OLD / name)
    merged = a.merge(b, on=keys, how="outer", suffixes=("", "_old"), indicator=True)
    worst, column = 0., ""
    for col in a.columns:
        if col in keys or col + "_old" not in merged:
            continue
        if pd.api.types.is_bool_dtype(a[col]) or merged[col].dtype == object:
            same = merged[col].astype(str).eq(merged[col + "_old"].astype(str)) | (merged[col].isna() & merged[col + "_old"].isna())
            if not same.all():
                worst, column = float("inf"), col
            continue
        if not pd.api.types.is_numeric_dtype(a[col]):
            continue
        gap = (pd.to_numeric(merged[col], errors="coerce") - pd.to_numeric(merged[col + "_old"], errors="coerce")).abs().max()
        if np.isfinite(gap) and gap > worst:
            worst, column = float(gap), col
    report[name] = dict(rows=len(a), unmatched=int((merged._merge != "both").sum()), max_gap=worst, column=column)
    if report[name]["unmatched"] or worst > TOLERANCE.get(name, 1e-6):
        failed.append(name)
(RESULTS / "gate_06_experiments.json").write_text(json.dumps(report, indent=2))
for name, row in report.items():
    print(name, row)
print("GATE 06", "PASSED" if not failed else f"DIFFERENCES: {failed}")
raise SystemExit(1 if failed else 0)
