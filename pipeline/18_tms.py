"""Independent-cohort validation of the frozen B clock and D candidates in Tabula Muris Senis."""
from concurrent.futures import ProcessPoolExecutor
import warnings

from common import ORGANS, RAW, RESULTS, ages, config, folds, master as load_master, organ_data
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import false_discovery_control, rankdata, spearmanr
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

from clock.features import FeatureBuilder
from clock.modeling import en_fit

TMS = str(RAW / "tms" / "tabula-muris-senis-{}-processed-official-annotations-{}.h5ad")
OUT = RESULTS / "08_tms"
SEED = 20261123
PRIMARY_AGES = {3, 18, 21, 24}
PRIMARY = {"Kidney": ("droplet", "Kidney"), "Lung": ("droplet", "Lung"), "Muscle": ("droplet", "Limb_Muscle"),
           "BAT": ("facs", "BAT"), "gWAT": ("facs", "GAT"), "Heart": ("facs", "Heart"), "Liver": ("facs", "Liver")}
SECONDARY = {"Kidney": ("facs", "Kidney"), "Lung": ("facs", "Lung"), "Muscle": ("facs", "Limb_Muscle")}
T_LABELS = ["T cell", "CD4-positive, alpha-beta T cell", "CD8-positive, alpha-beta T cell"]
CROSSWALK = {
    "BAT": {"Vascular endothelial cells": ["endothelial cell"], "Adipoce stem and progenitor cells": ["mesenchymal stem cell of adipose"]},
    "gWAT": {"Myeloid cells": ["myeloid cell"], "Lymphoid cells_T cells": T_LABELS, "Vascular endothelial cells": ["endothelial cell"],
             "Adipoce stem and progenitor cells": ["mesenchymal stem cell of adipose"]},
    "Heart": {"Ventricular cardiomyocytes": ["ventricular myocyte"], "Fibroblasts": ["fibroblast of cardiac tissue"],
              "Myeloid cells": ["monocyte", "macrophage"], "Vascular endothelial cells": ["endothelial cell of coronary artery"],
              "Lymphoid cells_T cells": ["T cell"]},
    "Kidney": {"Proximal tubule cells": ["kidney proximal convoluted tubule epithelial cell", "epithelial cell of proximal tubule",
                                         "kidney proximal straight tubule epithelial cell"],
               "Thick ascending limb of LOH cells": ["kidney loop of Henle thick ascending limb epithelial cell"],
               "Distal convoluted tubule cells": ["kidney distal convoluted tubule epithelial cell"], "Podocytes": ["podocyte"],
               "Lymphoid cells_B cells": ["B cell"], "Lymphoid cells_T cells": ["T cell"], "Fibroblasts": ["fibroblast"]},
    "Liver": {"Hepatocytes": ["hepatocyte"], "Lymphoid cells_T cells": T_LABELS, "Lymphoid cells_B cells": ["B cell"],
              "Myeloid cells": ["Kupffer cell", "myeloid leukocyte"]},
    "Lung": {"Myeloid cells_Alveolar macrophages": ["alveolar macrophage"], "Type II alveolar epithelial cells": ["type II pneumocyte"],
             "Fibroblasts": ["fibroblast of lung", "pulmonary interstitial fibroblast"]},
    "Muscle": {"Vascular endothelial cells": ["endothelial cell"], "Mural cells": ["smooth muscle cell"],
               "Fibro–adipogenic progenitors": ["mesenchymal stem cell"], "Myeloid cells": ["macrophage"],
               "Lymphoid cells": ["T cell", "B cell"]},
}


def read_tms(platform, name):
    with h5py.File(TMS.format(platform, name), "r") as f:
        o = f["obs"][()]
        decode = lambda key: np.array([x.decode() for x in f["uns"][key + "_categories"][()]])[o[key]]
        var = f["raw.var"][()]
        symbols = np.array([x.decode() for x in var["index"]])
        g = f["raw.X"]
        matrix = csr_matrix((g["data"][()], g["indices"][()], g["indptr"][()]), shape=(len(o), len(symbols)))
        return dict(matrix=matrix, symbols=symbols, label=decode("cell_ontology_class"), mouse=decode("mouse.id"),
                    age=np.array([int(a[:-1]) for a in decode("age")]), sex=decode("sex"))


def aggregate(t, mask):
    """Sum counts by mouse over the selected cells, returning log CPM with mouse metadata."""
    mice, group = np.unique(t["mouse"][mask], return_inverse=True)
    cells = np.flatnonzero(mask)
    weight = csr_matrix((np.ones(len(cells)), (group, cells)), shape=(len(mice), t["matrix"].shape[0]))
    counts = np.asarray((weight @ t["matrix"]).todense())
    library = counts.sum(1, keepdims=True)
    meta = pd.DataFrame({"mouse": t["mouse"][mask], "age": t["age"][mask], "sex": t["sex"][mask]}).drop_duplicates("mouse").set_index("mouse").loc[mice]
    return np.log1p(1e6 * counts / library), counts, meta, np.bincount(group, minlength=len(mice))


def shared_genes(data, symbols):
    unique = pd.Series(data.symbols).value_counts()
    keep = set(unique[unique == 1].index) & set(pd.Series(symbols).value_counts().loc[lambda v: v == 1].index)
    return np.array([i for i, s in enumerate(data.symbols) if s in keep])


def fit_clock(organ, symbols):
    cfg, frame = config(), folds()
    data = organ_data(organ)
    y = ages().reindex(data.mice).to_numpy(float)
    x = np.log1p(1e6 * data.total_counts / data.total_library[:, None])
    allowed = set(shared_genes(data, symbols).tolist())

    def panel(train):
        builder = FeatureBuilder(cfg["features"], "celltype_en").fit(data, train, y)
        return np.array(sorted({e[2] for e in builder.entries} & allowed))

    prepared = []
    for fold, split in frame[frame["repeat"] == 1].groupby("outer_fold"):
        train = np.array([data.mouse_position[m] for m in split[split.role == "train"].mouse_id])
        test = np.array([data.mouse_position[m] for m in split[split.role == "test"].mouse_id])
        genes = panel(train)
        scaler = StandardScaler().fit(x[np.ix_(train, genes)])
        prepared.append((scaler.transform(x[np.ix_(train, genes)]), y[train], scaler.transform(x[np.ix_(test, genes)]), y[test]))
    grid = []
    for alpha in cfg["en"]["alphas"]:
        for ratio in cfg["en"]["l1_ratios"]:
            errors, good = [], True
            for xt, yt, xv, yv in prepared:
                model, ok = en_fit(xt, yt, alpha, ratio, cfg["en"])
                good &= bool(ok)
                errors.extend(np.abs(model.predict(xv) - yv))
            if good:
                grid.append((float(np.mean(errors)), -alpha, -ratio))
    cv_mae, alpha, ratio = min(grid)
    everyone = np.arange(len(y))
    genes = panel(everyone)
    scaler = StandardScaler().fit(x[np.ix_(everyone, genes)])
    model, ok = en_fit(scaler.transform(x[np.ix_(everyone, genes)]), y, -alpha, -ratio, cfg["en"])
    assert ok
    return data, model, genes, dict(pansci_cv_mae=cv_mae, alpha=-alpha, l1_ratio=-ratio, n_panel=len(genes), n_nonzero=int((model.coef_ != 0).sum()))


def auroc(score, label):
    ranks = rankdata(score)
    n1, n0 = label.sum(), (~label).sum()
    return (ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def score_clock(t, data, model, genes, keep_ages):
    mask = np.isin(t["age"], list(keep_ages))
    logged, _, meta, _ = aggregate(t, mask)
    position = {s: i for i, s in enumerate(t["symbols"])}
    z = StandardScaler().fit_transform(logged[:, [position[data.symbols[g]] for g in genes]])
    pred, age = model.predict(z), meta.age.to_numpy(float)
    rho = spearmanr(pred, age).statistic
    rng = np.random.default_rng(SEED)
    null = np.array([spearmanr(pred, rng.permutation(age)).statistic for _ in range(10000)])
    return dict(n_mice=len(age), ages=",".join(map(str, sorted(set(age.astype(int))))), spearman=rho, p=(1 + int((null >= rho).sum())) / 10001,
                auroc=auroc(pred, age >= 18) if (age <= 3).any() else np.nan), pd.DataFrame({"mouse": meta.index, "age": age, "sex": meta.sex.to_numpy(), "score": pred})


def ols(y, x):
    q = np.linalg.pinv(x)
    beta = q @ y
    residual = y - x @ beta
    dof = max(len(y) - x.shape[1], 1)
    se = np.sqrt((residual ** 2).sum(0) / dof * np.linalg.pinv(x.T @ x)[1, 1])
    return beta[1], np.divide(beta[1], se, out=np.zeros_like(se), where=se > 0)


def design(age, sex):
    columns = [np.ones(len(age)), age]
    if len(set(sex)) > 1:
        columns.append((sex == "male").astype(float))
    return np.column_stack(columns)


def candidates_layer(organ, platform, t, data):
    table = pd.read_csv(RESULTS / "05_interpret/expression_candidates.csv")
    table = table[table.organ == organ]
    master = load_master().query("organ==@organ").set_index("mouse_id").loc[data.mice]
    y, sex = master.age_months.to_numpy(float), master.sex.map({"M": "male", "F": "female"}).to_numpy()
    min_cells = 20 if platform == "droplet" else 10
    position = {s: i for i, s in enumerate(t["symbols"])}
    records, pools = [], []
    for row in table.itertuples():
        rec = dict(organ=organ, platform=platform, cell_type=row.cell_type, gene=row.gene_symbol, gene_id=row.gene_id, strict=row.strict, testable=False, reason="")
        labels = CROSSWALK[organ].get(row.cell_type)
        if labels is None:
            records.append({**rec, "reason": "no TMS cell type"})
            continue
        mask = np.isin(t["label"], labels) & np.isin(t["age"], list(PRIMARY_AGES))
        if not mask.any():
            records.append({**rec, "reason": "no cells"})
            continue
        logged, counts, meta, ncell = aggregate(t, mask)
        ok = ncell >= min_cells
        age = meta.age.to_numpy(float)[ok]
        if ok.sum() < 6 or (age <= 3).sum() < 2 or (age >= 18).sum() < 2:
            records.append({**rec, "reason": "too few mice"})
            continue
        if row.gene_symbol not in position:
            records.append({**rec, "reason": "gene absent"})
            continue
        j = position[row.gene_symbol]
        value, detected = logged[ok, j], (counts[ok, j] > 0).mean()
        if detected < .5 or np.std(value) == 0:
            records.append({**rec, "reason": "low detection", "n_mice": int(ok.sum())})
            continue
        sx = meta.sex.to_numpy()[ok]
        X = design(age, sx)
        fit = sm.OLS(value, X).fit(cov_type="HC3", use_t=True)
        low, high = fit.conf_int()[1]
        pan = data.type_matrix(row.cell_type, 20)
        reliable = np.isfinite(pan[:, 0])
        pan_beta, pan_t = ols(pan[reliable], design(y[reliable], sex[reliable]))
        symbol_index = {s: i for i, s in enumerate(data.symbols)}
        pan_slope = pan_beta[symbol_index[row.gene_symbol]]
        records.append({**rec, "testable": True, "n_mice": int(ok.sum()), "pansci_slope": pan_slope, "tms_slope": fit.params[1], "tms_low": low, "tms_high": high,
                        "p": fit.pvalues[1], "same_direction": bool(np.sign(pan_slope) == np.sign(fit.params[1]))})
        genes = [i for i, s in enumerate(data.symbols) if s in position]
        tms_idx = [position[data.symbols[i]] for i in genes]
        det = (counts[np.ix_(ok, tms_idx)] > 0).mean(0)
        var = logged[np.ix_(ok, tms_idx)].std(0)
        valid = (det >= .5) & (var > 0) & (pan[reliable][:, genes].std(0) > 0)
        tms_beta, _ = ols(logged[np.ix_(ok, tms_idx)][:, valid], X)
        pools.append(dict(key=len(records) - 1, gene=row.gene_symbol, symbols=data.symbols[genes][valid], mean=logged[np.ix_(ok, tms_idx)][:, valid].mean(0),
                          abs_t=np.abs(pan_t[genes][valid]), concordant=np.sign(pan_beta[genes][valid]) == np.sign(tms_beta)))
    return records, pools


def run(organ):
    platform, name = PRIMARY[organ]
    t = read_tms(platform, name)
    data, model, genes, info = fit_clock(organ, t["symbols"])
    rows, scores = [], []
    for analysis, keep in [("primary", PRIMARY_AGES), ("all_ages", {1, 3, 18, 21, 24, 30})]:
        result, score = score_clock(t, data, model, genes, keep)
        rows.append(dict(organ=organ, platform=platform, analysis=analysis, **info, **result))
        scores.append(score.assign(organ=organ, platform=platform, analysis=analysis))
    if organ in SECONDARY:
        p2, n2 = SECONDARY[organ]
        t2 = read_tms(p2, n2)
        d2, m2, g2, i2 = fit_clock(organ, t2["symbols"])
        result, score = score_clock(t2, d2, m2, g2, PRIMARY_AGES)
        rows.append(dict(organ=organ, platform=p2, analysis="platform_sensitivity", **i2, **result))
        scores.append(score.assign(organ=organ, platform=p2, analysis="platform_sensitivity"))
    records, pools = candidates_layer(organ, platform, t, data)
    return rows, pd.concat(scores), records, pools


def main():
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=7) as pool:
        output = list(pool.map(run, PRIMARY))
    clock = pd.DataFrame([r for o in output for r in o[0]])
    main_rows = clock.analysis == "primary"
    clock.loc[main_rows, "q"] = false_discovery_control(clock.loc[main_rows, "p"])
    clock.to_csv(OUT / "layer1_clock.csv", index=False)
    pd.concat([o[1] for o in output]).to_csv(OUT / "layer1_scores.csv", index=False)
    records, pools = [], []
    for o in output:
        offset = len(records)
        records.extend(o[2])
        pools.extend({**p, "key": p["key"] + offset} for p in o[3])
    cand = pd.DataFrame(records)
    test = cand.testable
    cand.loc[test, "q"] = false_discovery_control(cand.loc[test, "p"].astype(float))
    cand["replicated"] = test & cand.same_direction.eq(True) & (cand.q < .05)
    cand.to_csv(OUT / "layer2_candidates.csv", index=False)
    rng = np.random.default_rng(SEED)
    choices, chosen_genes = [], []
    for p in pools:
        row = cand.loc[p["key"]]
        i = np.flatnonzero(p["symbols"] == row.gene)
        mean_bin = pd.qcut(pd.Series(p["mean"]).rank(method="first"), 5, labels=False).to_numpy()
        t_bin = pd.qcut(pd.Series(p["abs_t"]).rank(method="first"), 5, labels=False).to_numpy()
        if not len(i):
            continue
        same = np.flatnonzero((mean_bin == mean_bin[i[0]]) & (t_bin == t_bin[i[0]]) & (p["symbols"] != row.gene))
        choices.append(p["concordant"][rng.choice(same, size=10000, replace=True)])
        chosen_genes.append(row.gene)
    matrix = np.column_stack(choices)
    null = np.mean(matrix, axis=1)
    observed = cand.loc[test, "same_direction"].astype(bool).mean()
    tested = cand[test]
    assert sorted(chosen_genes) == sorted(tested.gene)
    per_gene = pd.Series(chosen_genes).map(pd.Series(chosen_genes).value_counts())
    weights = (1 / per_gene).to_numpy() / pd.Series(chosen_genes).nunique()
    weighted_null = matrix @ weights
    gene_level = tested.assign(hit=tested.same_direction.astype(float)).groupby("gene").hit.mean()
    summary = dict(n_candidates=len(cand), n_testable=int(test.sum()), n_concordant=int(cand.loc[test, "same_direction"].astype(bool).sum()),
                   observed_concordance=observed, null_mean=null.mean(), null_low=np.quantile(null, .025), null_high=np.quantile(null, .975),
                   p=(1 + int((null >= observed).sum())) / 10001, n_replicated=int(cand.replicated.sum()), n_null_columns=len(choices),
                   n_unique_genes=len(gene_level), gene_weighted_concordance=gene_level.mean(), gene_weighted_null_mean=weighted_null.mean(),
                   gene_weighted_null_low=np.quantile(weighted_null, .025), gene_weighted_null_high=np.quantile(weighted_null, .975),
                   gene_weighted_p=(1 + int((weighted_null >= gene_level.mean() - 1e-12).sum())) / 10001,
                   n_replicated_genes=cand.loc[cand.replicated, "gene"].nunique())
    pd.DataFrame([summary]).to_csv(OUT / "layer2_summary.csv", index=False)
    np.save(OUT / "layer2_null.npy", null)
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
    print(clock[["organ", "platform", "analysis", "n_mice", "ages", "n_panel", "n_nonzero", "pansci_cv_mae", "spearman", "p", "q", "auroc"]].round(4).to_string(index=False))
    print(summary)
    print(cand.reason.value_counts().to_dict())
    print(cand[cand.replicated][["organ", "cell_type", "gene", "n_mice", "pansci_slope", "tms_slope", "q"]].round(4).to_string(index=False))


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
