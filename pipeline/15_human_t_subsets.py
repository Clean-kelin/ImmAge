"""Does the human T-cell age association survive adjustment for T-cell subset composition?"""
from concurrent.futures import ProcessPoolExecutor
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import false_discovery_control
import statsmodels.api as sm

from common import RAW, REFERENCE, RESULTS
from human_panel import candidate_panel

OLD = REFERENCE / "outputs/20261119_human_tb"
OUT = RESULTS / "07_human_t_subsets"
GENES = ["Hnrnpll", "Slc7a8", "Chn2", "Noct", "Rasgef1b"]
COHORTS = ["OneK1K", "AIDA"]
SUBSETS = ["CD4_naive", "CD4_memory", "CD8_naive", "CD8_memory", "Treg", "other"]
LABELS = {
    "naive thymus-derived CD4-positive, alpha-beta T cell": "CD4_naive",
    "central memory CD4-positive, alpha-beta T cell": "CD4_memory",
    "effector memory CD4-positive, alpha-beta T cell": "CD4_memory",
    "naive thymus-derived CD8-positive, alpha-beta T cell": "CD8_naive",
    "central memory CD8-positive, alpha-beta T cell": "CD8_memory",
    "effector memory CD8-positive, alpha-beta T cell": "CD8_memory",
    "CD8-positive, alpha-beta memory T cell": "CD8_memory",
    "CD8-positive, alpha-beta cytotoxic T cell": "CD8_memory",
    "regulatory T cell": "Treg",
}


def t_panel():
    panel = candidate_panel()
    panel = panel[(panel.lineage == "T") & panel.gene_symbol.isin(GENES)]
    assert panel.gene_symbol.is_unique and len(panel) == len(GENES)
    return panel.set_index("gene_symbol")


def is_t(label):
    return "T cell" in label or label in ("double negative T regulatory cell", "double negative thymocyte")


def aggregate(cohort):
    path, = list((RAW / "human" / cohort).glob("*.h5ad"))
    table = t_panel().loc[GENES]
    prefix = "raw/" if cohort == "AIDA" else ""
    with h5py.File(path) as f:
        o = f["obs"]
        codes = lambda k: o[k + "/codes"][:]
        cats = lambda k: o[k + "/categories"].asstr()[:]
        donors, dc = cats("donor_id"), codes("donor_id").astype(int)
        batch = "institute" if cohort == "AIDA" else "pool_number"
        bc, batch_names = codes(batch), cats(batch)
        labels, cc = cats("cell_type"), codes("cell_type")
        subset = np.array([SUBSETS.index(LABELS.get(t, "other")) if is_t(t) else -1 for t in labels])
        age = np.array([int(s.split("-")[0]) for s in cats("development_stage")])[codes("development_stage")]
        meta = pd.DataFrame(dict(d=dc, age=age, sex=cats("sex")[codes("sex")])).drop_duplicates().set_index("d").sort_index()
        assert len(meta) == len(donors)
        X = f[prefix + "X"]
        ids = f[prefix + "var/_index"].asstr()[:]
        js = [int(np.flatnonzero(ids == i)[0]) for i in table.human_id]
        ptr = X["indptr"][:]
        shape = (len(donors), len(SUBSETS))
        nc, lib = np.zeros(shape, np.int64), np.zeros(shape, np.int64)
        agg = np.zeros((*shape, len(js)), np.int64)
        batches = np.zeros((*shape, len(batch_names)), np.int64)
        for start in range(0, len(dc), 5000):
            stop = min(start + 5000, len(dc))
            a, b = ptr[start], ptr[stop]
            A = csr_matrix((X["data"][a:b].astype(np.int64), X["indices"][a:b], ptr[start:stop + 1] - a), shape=(stop - start, len(ids)))
            kind = subset[cc[start:stop]]
            keep = kind >= 0
            d, s = dc[start:stop][keep], kind[keep]
            np.add.at(nc, (d, s), 1)
            np.add.at(lib, (d, s), np.asarray(A.sum(1)).ravel()[keep])
            np.add.at(agg, (d, s), A[:, js].toarray()[keep])
            np.add.at(batches, (d, s, bc[start:stop][keep]), 1)
    np.savez_compressed(OUT / f"{cohort}_aggregate.npz", donors=donors, age=meta.age.to_numpy(), male=meta.sex.eq("male").to_numpy(),
                        nc=nc, lib=lib, agg=agg, batches=batches)
    return cohort


def fit(y, age, male, design):
    X = np.column_stack([np.ones(len(age)), age, male, design]) if design.shape[1] else np.column_stack([np.ones(len(age)), age, male])
    _, r = np.linalg.qr(X)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        import scipy.linalg
        _, _, piv = scipy.linalg.qr(X, pivoting=True, mode="economic")
        rank = np.linalg.matrix_rank(X)
        chosen = sorted(set(piv[:rank]) | {0, 1, 2})[:rank]
        X = X[:, chosen]
    res = sm.OLS(y, X).fit(cov_type="HC3", use_t=True)
    low, high = res.conf_int()[1]
    return dict(n=len(y), slope=res.params[1], low=low, high=high, p=res.pvalues[1], std_slope=res.params[1] * np.std(age) / np.std(y))


def batch_design(counts):
    """Match the archive: drop donors from singleton pure batches, then use batch fractions."""
    frame = pd.DataFrame(counts)
    frame = frame.loc[:, frame.sum() > 0]
    single = (frame > 0).sum() == 1
    keep = ~frame.loc[:, single].gt(0).any(axis=1).to_numpy()
    frame = frame[keep]
    frame = frame.loc[:, frame.sum() > 0]
    return keep, frame.div(frame.sum(axis=1), axis=0).iloc[:, 1:].to_numpy()


def analyze(cohort):
    z = np.load(OUT / f"{cohort}_aggregate.npz", allow_pickle=False)
    nc, lib, agg, batches, age, male = z["nc"], z["lib"], z["agg"], z["batches"], z["age"], z["male"]
    rows = []
    total_n, total_lib = nc.sum(1), lib.sum(1)
    use = total_n >= 20
    idx = np.flatnonzero(use)
    keep, design = batch_design(batches[idx].sum(1))
    idx = idx[keep]
    logged = np.log(nc[idx] + .5)
    clr = (logged - logged.mean(1, keepdims=True))[:, :-1]
    for j, gene in enumerate(GENES):
        y = np.log1p(1e6 * agg[idx, :, j].sum(1) / total_lib[idx])
        rows.append(dict(cohort=cohort, gene=gene, analysis="total_T", subset="all", **fit(y, age[idx], male[idx], design)))
        rows.append(dict(cohort=cohort, gene=gene, analysis="total_T_composition", subset="all", **fit(y, age[idx], male[idx], np.column_stack([design, clr]))))
        for s, name in enumerate(SUBSETS[:-1]):
            where = np.flatnonzero(nc[:, s] >= 20)
            k, d = batch_design(batches[where, s])
            where = where[k]
            value = np.log1p(1e6 * agg[where, s, j] / lib[where, s])
            if len(where) >= 20 and (agg[where, s, j] > 0).mean() >= .5 and np.std(value) > 0:
                rows.append(dict(cohort=cohort, gene=gene, analysis="within_subset", subset=name, **fit(value, age[where], male[where], d)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    missing = [c for c in COHORTS if not (OUT / f"{c}_aggregate.npz").exists()]
    if missing:
        with ProcessPoolExecutor(max_workers=2) as pool:
            print(list(pool.map(aggregate, missing)), flush=True)
    result = pd.concat([analyze(c) for c in COHORTS], ignore_index=True)
    result["q"] = np.nan
    for (_, analysis), part in result.groupby(["cohort", "analysis"]):
        result.loc[part.index, "q"] = false_discovery_control(part.p)
    if (OLD / "human_slopes.csv").exists():
        old = pd.read_csv(OLD / "human_slopes.csv").query("batch_adjusted")
        check = result[result.analysis == "total_T"].merge(old, on=["cohort", "gene"], suffixes=("", "_old"))
        gap = (check.slope - check.slope_old).abs().max()
        print("gate rows", len(check), "max slope difference", gap, flush=True)
        assert len(check) == 10 and gap < 1e-9 and check.n.eq(check.n_old).all(), "gate failed"
    mouse = t_panel().mouse_slope
    result["mouse_slope"] = result.gene.map(mouse)
    result["same_direction"] = np.sign(result.slope) == np.sign(result.mouse_slope)
    result.to_csv(OUT / "results.csv", index=False)
    a = result[result.analysis == "total_T_composition"].pivot(index="gene", columns="cohort", values=["slope", "q", "same_direction"])
    print(a.to_string())
    w = result[result.analysis == "within_subset"].assign(hit=lambda d: d.same_direction & (d.q < .05))
    print(w.pivot_table(index="gene", columns=["cohort", "subset"], values="hit", aggfunc="first").to_string())
