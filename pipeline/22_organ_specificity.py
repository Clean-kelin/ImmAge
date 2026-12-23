"""Stage 22: is a candidate's age trend specific to its organ? (Fig. 5g, Table S18)

Exploratory analysis added after inspecting results. For each candidate, the age slope of expression is estimated in
the same cell type of every organ with enough mice (expression ~ age + sex, HC3). The scan classifies candidates
selected in one organ; the organ contrast tests the candidate organ's slope against the mean slope of the other organs
in one model with organ-specific intercepts and slopes, clustering standard errors by mouse.
"""
from common import ARTIFACTS, ORGANS, RESULTS
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

OUT = RESULTS / "22_organ_specificity"
CASES = [("Heart", "Vascular endothelial cells", "Mboat2"), ("Liver", "Myeloid cells", "Gpnmb")]
MIN_CELLS, MIN_MICE = 20, 20
MIN_OTHER_ORGANS, P_OWN, P_OTHER, MIN_OTHER_EXPRESSION = 3, 1e-4, .05, 1.0


def series(organ, cell_type, gene_id, cohort, master):
    with np.load(ARTIFACTS / f"pseudobulk/{organ}.npz") as z:
        which = (z["cell_type"] == cell_type) & (z["n_cells"] >= MIN_CELLS) & np.isin(z["mouse_id"], list(cohort))
        hit = np.flatnonzero(z["gene_id"] == gene_id)
        if not which.any() or not len(hit):
            return None
        frame = pd.DataFrame(dict(mouse_id=z["mouse_id"][which], value=np.log1p(1e6 * z["counts"][which, hit[0]] / z["library_size"][which])))
    return frame.merge(master[master.organ == organ][["mouse_id", "age_months", "sex"]], on="mouse_id").assign(organ=organ)


def slope(frame):
    fit = smf.ols("value ~ age_months + C(sex)", frame).fit(cov_type="HC3")
    low, high = fit.conf_int().loc["age_months"]
    return fit.params["age_months"], low, high, fit.pvalues["age_months"]


OUT.mkdir(parents=True, exist_ok=True)
cohort = set(pd.read_csv(ARTIFACTS / "cv/folds_mouse_level.csv", dtype={"mouse_id": str}).mouse_id)
master = pd.read_csv(ARTIFACTS / "tables/mouse_organ_master.csv", dtype={"mouse_id": str})
features = pd.read_csv(RESULTS / "05_interpret/expression_all.csv.gz")

# Scan: every candidate selected in one organ, compared with the same cell type in the other organs.
scan = []
for r in pd.read_csv(RESULTS / "05_interpret/expression_candidates.csv").query("organs_pair_candidate == 1").itertuples():
    fits = {}
    for organ in ORGANS:
        f = series(organ, r.cell_type, r.gene_id, cohort, master)
        if f is not None and len(f) >= MIN_MICE and f.value.std() > 0:
            fits[organ] = (*slope(f), f.value.mean())
    if r.organ not in fits:
        continue
    own, others = fits[r.organ], {k: v for k, v in fits.items() if k != r.organ}
    same = [k for k, v in others.items() if v[3] < P_OTHER and np.sign(v[0]) == np.sign(own[0])]
    scan.append(dict(organ=r.organ, cell_type=r.cell_type, gene_id=r.gene_id, gene=r.gene_symbol, strict=r.strict, slope=own[0], p=own[3],
                     mean_log_cpm=own[4], other_organs=len(others), other_same_direction_significant=len(same), same_direction_organs=";".join(same),
                     max_abs_other_slope=max((abs(v[0]) for v in others.values()), default=np.nan),
                     median_other_mean_log_cpm=np.median([v[4] for v in others.values()]) if others else np.nan))
scan = pd.DataFrame(scan)
scan["comparable"] = (scan.other_organs >= MIN_OTHER_ORGANS) & (scan.p < P_OWN)
scan["class"] = np.select([~scan.comparable, (scan.other_same_direction_significant == 0) & (scan.median_other_mean_log_cpm >= MIN_OTHER_EXPRESSION),
                           scan.other_same_direction_significant == 0, scan.other_same_direction_significant == 1],
                          ["not comparable", "organ-specific", "no trend elsewhere, low expression elsewhere", "same trend in 1 other organ"],
                          default="same trend in >=2 other organs")
scan.sort_values(["class", "p"]).to_csv(OUT / "scan.csv", index=False)
print(scan["class"].value_counts().to_string())
print(scan[scan["class"] == "organ-specific"][["organ", "cell_type", "gene", "slope", "p", "max_abs_other_slope"]].to_string(index=False))
tms = pd.read_csv(RESULTS / "08_tms/layer2_candidates.csv")
slopes, contrasts, values = [], [], []
for target, cell_type, gene in CASES:
    gene_id = features[features.gene_symbol == gene].gene_id.iloc[0]
    frames = [f for o in ORGANS if (f := series(o, cell_type, gene_id, cohort, master)) is not None and len(f) >= MIN_MICE]
    data = pd.concat(frames, ignore_index=True)
    data["case"] = f"{gene} · {target}"
    values.append(data)
    for organ, g in data.groupby("organ"):
        fit = smf.ols("value ~ age_months + C(sex)", g).fit(cov_type="HC3")
        low, high = fit.conf_int().loc["age_months"]
        row = features[(features.organ == organ) & (features.cell_type == cell_type) & (features.gene_id == gene_id)]
        slopes.append(dict(case=f"{gene} · {target}", gene=gene, cell_type=cell_type, organ=organ, target=organ == target, n_mice=len(g),
                           mean_log_cpm=g.value.mean(), slope=fit.params["age_months"], low=low, high=high, p=fit.pvalues["age_months"],
                           folds_in_panel=int(row.folds_in_panel.iloc[0]) if len(row) else 0,
                           candidate=bool(row.expanded.iloc[0]) if len(row) else False))
    fit = smf.ols("value ~ C(organ) + C(organ):age_months + C(organ):C(sex)", data).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(data.mouse_id)[0]})
    names = [n for n in fit.params.index if n.endswith(":age_months")]
    weights = np.array([1. if f"[{target}]" in n else -1. / (len(names) - 1) for n in names])
    vector = pd.Series(0., index=fit.params.index)
    vector[names] = weights
    test = fit.t_test(vector.to_numpy())
    row = tms[(tms.organ == target) & (tms.cell_type == cell_type) & (tms.gene_id == gene_id)].iloc[0]
    contrasts.append(dict(case=f"{gene} · {target}", organs=len(names), target_minus_others=float(test.effect[0]), low=float(test.conf_int()[0][0]),
                          high=float(test.conf_int()[0][1]), p=float(test.pvalue), tms_mice=row.n_mice, tms_slope=row.tms_slope, tms_p=row.p, tms_q=row.q))
pd.DataFrame(slopes).to_csv(OUT / "organ_slopes.csv", index=False)
pd.concat(values).to_csv(OUT / "values.csv.gz", index=False)
table = pd.DataFrame(contrasts)
table.to_csv(OUT / "contrast.csv", index=False)
print(pd.DataFrame(slopes).round(4).to_string(index=False))
print(table.round(4).to_string(index=False))
