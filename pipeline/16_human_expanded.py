"""Experiment 7b: all eligible T, B and myeloid candidates, adjusted for within-lineage composition."""
from concurrent.futures import ProcessPoolExecutor
import importlib
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import false_discovery_control

from common import RAW, RESULTS
from human_panel import candidate_panel

base = importlib.import_module("15_human_t_subsets")
OLD, COHORTS = base.OLD, base.COHORTS
OUT = RESULTS / "07b_human_expanded"
CATEGORIES = [("T", s) for s in base.SUBSETS] + [("B", "naive"), ("B", "memory"), ("B", "other"), ("Mono", "CD14"), ("Mono", "CD16")]


def category(label):
    if base.is_t(label):
        return CATEGORIES.index(("T", base.LABELS.get(label, "other")))
    if "B cell" in label:
        kind = "naive" if label == "naive B cell" else "memory" if label == "memory B cell" else "other"
        return CATEGORIES.index(("B", kind))
    if label == "CD14-positive monocyte":
        return CATEGORIES.index(("Mono", "CD14"))
    if label == "CD14-low, CD16-positive monocyte":
        return CATEGORIES.index(("Mono", "CD16"))
    return -1


def aggregate(args):
    cohort, ids_wanted = args
    path, = list((RAW / "human" / cohort).glob("*.h5ad"))
    prefix = "raw/" if cohort == "AIDA" else ""
    with h5py.File(path) as f:
        o = f["obs"]
        codes = lambda k: o[k + "/codes"][:]
        cats = lambda k: o[k + "/categories"].asstr()[:]
        donors, dc = cats("donor_id"), codes("donor_id").astype(int)
        batch = "institute" if cohort == "AIDA" else "pool_number"
        bc, batch_names = codes(batch), cats(batch)
        labels, cc = cats("cell_type"), codes("cell_type")
        kind_of = np.array([category(t) for t in labels])
        age = np.array([int(s.split("-")[0]) for s in cats("development_stage")])[codes("development_stage")]
        meta = pd.DataFrame(dict(d=dc, age=age, sex=cats("sex")[codes("sex")])).drop_duplicates().set_index("d").sort_index()
        X = f[prefix + "X"]
        ids = pd.Index(f[prefix + "var/_index"].asstr()[:])
        present = [i for i in ids_wanted if i in ids]
        js = ids.get_indexer(present)
        ptr = X["indptr"][:]
        shape = (len(donors), len(CATEGORIES))
        nc, lib = np.zeros(shape, np.int64), np.zeros(shape, np.int64)
        agg = np.zeros((*shape, len(js)), np.int64)
        batches = np.zeros((*shape, len(batch_names)), np.int64)
        for start in range(0, len(dc), 5000):
            stop = min(start + 5000, len(dc))
            a, b = ptr[start], ptr[stop]
            A = csr_matrix((X["data"][a:b].astype(np.int64), X["indices"][a:b], ptr[start:stop + 1] - a), shape=(stop - start, len(ids)))
            kind = kind_of[cc[start:stop]]
            keep = kind >= 0
            d, s = dc[start:stop][keep], kind[keep]
            np.add.at(nc, (d, s), 1)
            np.add.at(lib, (d, s), np.asarray(A.sum(1)).ravel()[keep])
            np.add.at(agg, (d, s), A[:, js].toarray()[keep])
            np.add.at(batches, (d, s, bc[start:stop][keep]), 1)
    np.savez_compressed(OUT / f"{cohort}_aggregate.npz", present=np.array(present), age=meta.age.to_numpy(), male=meta.sex.eq("male").to_numpy(),
                        nc=nc, lib=lib, agg=agg, batches=batches)
    return cohort


def analyze(cohort, panel):
    z = np.load(OUT / f"{cohort}_aggregate.npz", allow_pickle=False)
    present = list(z["present"])
    nc, lib, agg, batches, age, male = z["nc"], z["lib"], z["agg"], z["batches"], z["age"], z["male"]
    rows = []
    for lineage in ("T", "B", "Mono"):
        slots = [i for i, c in enumerate(CATEGORIES) if c[0] == lineage]
        n, library = nc[:, slots].sum(1), lib[:, slots].sum(1)
        idx = np.flatnonzero(n >= 20)
        keep, design = base.batch_design(batches[idx][:, slots].sum(1))
        idx = idx[keep]
        logged = np.log(nc[idx][:, slots] + .5)
        clr = (logged - logged.mean(1, keepdims=True))[:, :-1]
        for human_id in sorted(set(panel.loc[panel.lineage == lineage, "human_id"]) - {""}):
            rec = dict(cohort=cohort, lineage=lineage, human_id=human_id, covered=False)
            if human_id in present:
                j = present.index(human_id)
                count = agg[idx][:, slots, j].sum(1)
                y = np.log1p(1e6 * count / library[idx])
                if len(idx) >= 20 and (count > 0).mean() >= .5 and np.std(y) > 0:
                    plain = base.fit(y, age[idx], male[idx], design)
                    adjusted = base.fit(y, age[idx], male[idx], np.column_stack([design, clr]))
                    rec.update(covered=True, n=adjusted["n"], unadjusted_slope=plain["slope"], slope=adjusted["slope"], low=adjusted["low"],
                               high=adjusted["high"], p=adjusted["p"], std_slope=adjusted["std_slope"])
            rows.append(rec)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    panel = candidate_panel()
    panel.to_csv(OUT / "candidate_panel.csv", index=False)
    wanted = sorted(set(panel.human_id) - {""})
    missing = [(c, wanted) for c in COHORTS if not (OUT / f"{c}_aggregate.npz").exists()]
    if missing:
        with ProcessPoolExecutor(max_workers=2) as pool:
            print(list(pool.map(aggregate, missing)), flush=True)
    frame = pd.concat([analyze(c, panel) for c in COHORTS], ignore_index=True)
    both = frame[frame.covered].groupby(["lineage", "human_id"]).cohort.nunique().loc[lambda v: v == 2].index
    tested = frame.set_index(["lineage", "human_id"]).index.isin(both)
    frame["tested"] = tested
    frame["q"] = np.nan
    for cohort, part in frame[frame.tested].groupby("cohort"):
        frame.loc[part.index, "q"] = false_discovery_control(part.p)
    frame.to_csv(OUT / "cohort_results.csv", index=False)
    if (OLD / "human_slopes.csv").exists():
        old = pd.read_csv(OLD / "human_slopes.csv").query("batch_adjusted")
        mapping = pd.read_csv(OLD / "candidate_results.csv", encoding="utf-8-sig").set_index("gene").human_id
        old = old.assign(human_id=old.gene.map(mapping), lineage="T")
        check = frame.merge(old, on=["cohort", "lineage", "human_id"], suffixes=("", "_old"))
        gap = (check.unadjusted_slope - check.slope_old).abs().max()
        print("gate rows", len(check), "max unadjusted slope difference", gap, flush=True)
        assert len(check) == 10 and gap < 1e-9, "gate failed"
    wide = frame[frame.tested].pivot(index=["lineage", "human_id"], columns="cohort", values=["slope", "q"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    out = panel.merge(wide.reset_index(), on=["lineage", "human_id"], how="left")
    out["tested"] = out.q_AIDA.notna()
    conflict = out[out.tested].groupby(["lineage", "human_id"]).mouse_slope.agg(lambda v: np.sign(v).nunique() > 1)
    out["mouse_direction_conflict"] = [bool(conflict.get((a, b), False)) for a, b in zip(out.lineage, out.human_id)]
    same = (np.sign(out.slope_AIDA) == np.sign(out.mouse_slope)) & (np.sign(out.slope_OneK1K) == np.sign(out.mouse_slope))
    out["human_replicated"] = out.tested & same & (out.q_AIDA < .05) & (out.q_OneK1K < .05) & ~out.mouse_direction_conflict
    out.to_csv(OUT / "candidate_results.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 100)
    print("candidates", len(out), "mapped", int(out.human_id.ne("").sum()), "tested rows", int(out.tested.sum()), "tested units", len(both))
    print(out[out.tested][["organ", "lineage", "gene_symbol", "mouse_slope", "slope_OneK1K", "q_OneK1K", "slope_AIDA", "q_AIDA", "human_replicated"]].round(5).to_string(index=False))
