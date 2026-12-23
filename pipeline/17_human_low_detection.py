"""Exploratory test of mapped candidates that missed the 50% donor-detection threshold."""
import importlib

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

b = importlib.import_module("16_human_expanded")
base = b.base
OUT = b.OUT.parent / "07c_human_low_detection"
MIN_DETECTED = .2


def analyze(cohort, panel):
    z = np.load(b.OUT / f"{cohort}_aggregate.npz", allow_pickle=False)
    present = list(z["present"])
    nc, lib, agg, batches, age, male = z["nc"], z["lib"], z["agg"], z["batches"], z["age"], z["male"]
    rows = []
    for lineage, group in panel.groupby("lineage"):
        slots = [i for i, c in enumerate(b.CATEGORIES) if c[0] == lineage]
        n, library = nc[:, slots].sum(1), lib[:, slots].sum(1)
        idx = np.flatnonzero(n >= 20)
        keep, design = base.batch_design(batches[idx][:, slots].sum(1))
        idx = idx[keep]
        logged = np.log(nc[idx][:, slots] + .5)
        clr = (logged - logged.mean(1, keepdims=True))[:, :-1]
        for human_id in sorted(set(group.human_id)):
            rec = dict(cohort=cohort, lineage=lineage, human_id=human_id, covered=False, detected=np.nan)
            if human_id in present:
                count = agg[idx][:, slots, present.index(human_id)].sum(1)
                y = np.log1p(1e6 * count / library[idx])
                rec["detected"] = float((count > 0).mean())
                if rec["detected"] >= MIN_DETECTED and np.std(y) > 0:
                    fit = base.fit(y, age[idx], male[idx], np.column_stack([design, clr]))
                    rec.update(covered=True, n=fit["n"], slope=fit["slope"], low=fit["low"], high=fit["high"], p=fit["p"])
            rows.append(rec)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    h = pd.read_csv(b.OUT / "candidate_results.csv")
    panel = h[h.human_id.notna() & ~h.tested].copy()
    frame = pd.concat([analyze(c, panel) for c in b.COHORTS], ignore_index=True)
    both = frame[frame.covered].groupby(["lineage", "human_id"]).cohort.nunique().loc[lambda v: v == 2].index
    frame["tested"] = frame.set_index(["lineage", "human_id"]).index.isin(both)
    frame["q"] = np.nan
    for _, part in frame[frame.tested].groupby("cohort"):
        frame.loc[part.index, "q"] = false_discovery_control(part.p)
    frame.to_csv(OUT / "cohort_results.csv", index=False)
    wide = frame[frame.tested].pivot(index=["lineage", "human_id"], columns="cohort", values=["slope", "low", "high", "q", "detected"])
    wide.columns = [f"{x}_{y}" for x, y in wide.columns]
    out = panel[["organ", "cell_type", "lineage", "gene_symbol", "human_id", "mouse_slope"]].merge(wide.reset_index(), on=["lineage", "human_id"], how="left")
    out["tested"] = out.q_AIDA.notna()
    same = (np.sign(out.slope_AIDA) == np.sign(out.mouse_slope)) & (np.sign(out.slope_OneK1K) == np.sign(out.mouse_slope))
    out["exploratory_support"] = out.tested & same & (out.q_AIDA < .05) & (out.q_OneK1K < .05)
    out.to_csv(OUT / "candidate_results.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print("not tested in 7b", len(panel), "tested here", int(out.tested.sum()), "supported", int(out.exploratory_support.sum()))
    print(out[["organ", "lineage", "gene_symbol", "mouse_slope", "detected_OneK1K", "detected_AIDA", "slope_OneK1K", "q_OneK1K", "slope_AIDA", "q_AIDA", "exploratory_support"]].round(4).to_string(index=False))
