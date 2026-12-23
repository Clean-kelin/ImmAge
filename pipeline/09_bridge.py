"""Do genes ranked by D on training mice carry B's held-out predictive signal?"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import traceback

from common import ARTIFACTS, ORGANS, RESULTS, ages, config, folds
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from clock.modeling import en_fit

OUT = RESULTS / "01_bridge_ablation"
PANELS = RESULTS / "02_models"
D_FOLDS = RESULTS / "02_candidate_pipeline_v2/perm_0000"
TOPK = [5, 10, 20, 50]
RANDOM_DRAWS = 20
SEED = 20261122
BINS = 5


def matched_random(pick, pool, x, rng):
    """Draw one unselected gene from the same training mean-by-variance bin as each pick."""
    mean = pd.Series(x.mean(0)).rank(pct=True).to_numpy()
    var = pd.Series(x.var(0)).rank(pct=True).to_numpy()
    cell = np.minimum((mean * BINS).astype(int), BINS - 1) * BINS + np.minimum((var * BINS).astype(int), BINS - 1)
    free = np.setdiff1d(pool, pick)
    chosen, fallback = [], 0
    for gene in rng.permutation(pick):
        options = np.setdiff1d(free[cell[free] == cell[gene]], chosen)
        if not len(options):
            options = np.setdiff1d(free, chosen)
            fallback += 1
        chosen.append(int(rng.choice(options)))
    return np.array(chosen), fallback


def fit_predict(raw, y, train, test, keep, params, settings):
    scaler = StandardScaler().fit(raw[np.ix_(train, keep)])
    model, ok = en_fit(scaler.transform(raw[np.ix_(train, keep)]), y[train], params.alpha, params.l1_ratio, settings)
    return model.predict(scaler.transform(raw[np.ix_(test, keep)])), bool(ok)


def run_organ(organ):
    target = OUT / f"{organ}.csv.gz"
    if target.exists():
        return organ, "reused"
    settings = config()["en"]
    frame = folds()
    mice = sorted(set(frame.mouse_id))
    index = pd.Index(mice)
    y = ages().reindex(mice).to_numpy(float)
    with np.load(ARTIFACTS / f"pseudobulk/{organ}.npz") as z:
        selected = np.isin(z["mouse_id"], mice)
        rows, counts, library = z["mouse_id"][selected], z["counts"][selected], z["library_size"][selected]
        names = pd.Index(z["gene_id"])
    raw = np.stack([np.log1p(1e6 * counts[rows == m].sum(0) / library[rows == m].sum()) for m in mice])
    panels = pd.read_json(PANELS / organ / "matched_panels.jsonl.gz", lines=True).query("inner_fold==0")
    chosen = pd.read_csv(PANELS / organ / "selected.csv").query("model=='matched_pb_en'").set_index(["repeat", "outer_fold"])
    d = pd.read_csv(D_FOLDS / f"{organ}.folds.csv.gz", usecols=["gene_id", "mean_coef", "repeat", "outer_fold"])
    records = []
    for row in panels.itertuples():
        r, f = int(row.repeat), int(row.outer_fold)
        split = frame[(frame["repeat"] == r) & (frame.outer_fold == f)]
        train = index.get_indexer(split[split.role == "train"].mouse_id)
        test = index.get_indexer(split[split.role == "test"].mouse_id)
        assert list(index[train]) == row.train and list(index[test]) == row.validation
        panel = names.get_indexer(row.genes)
        assert (panel >= 0).all()
        params = chosen.loc[(r, f)]
        part = d[(d["repeat"] == r) & (d.outer_fold == f)]
        score = part.assign(value=part.mean_coef.abs()).groupby("gene_id").value.sum()
        score = score[score > 1e-12].reindex(names[panel]).dropna().sort_index().sort_values(ascending=False, kind="stable")
        ranked = names.get_indexer(score.index)
        rng = np.random.default_rng([SEED, ORGANS.index(organ), r, f])

        def add(k, arm, draw, keep, fallback=0):
            pred, ok = fit_predict(raw, y, train, test, keep, params, settings)
            records.extend((organ, r, f, index[m], y[m], k, arm, draw, p, ok, fallback) for m, p in zip(test, pred))

        add(0, "baseline", -1, panel)
        for k in TOPK:
            pick = ranked[:k]
            add(k, "remove_D", -1, np.setdiff1d(panel, pick))
            add(k, "keep_D", -1, np.sort(pick))
            for draw in range(RANDOM_DRAWS):
                order = np.sort(panel)
                random_set, fallback = matched_random(np.searchsorted(order, pick), np.arange(len(order)),
                                                      raw[np.ix_(train, order)], rng)
                random_genes = order[random_set]
                add(k, "remove_random", draw, np.setdiff1d(panel, random_genes), fallback)
                add(k, "keep_random", draw, np.sort(random_genes), fallback)
    out = pd.DataFrame(records, columns=["organ", "repeat", "outer_fold", "mouse_id", "true_age", "k", "arm", "draw",
                                         "predicted_age", "converged", "fallback_bins"])
    OUT.mkdir(exist_ok=True)
    out.to_csv(target, index=False, compression="gzip")
    return organ, "done"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--organs", nargs="+", default=ORGANS)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_organ, o): o for o in args.organs}
        for future in as_completed(futures):
            try:
                print(*future.result(), flush=True)
            except Exception:
                failed += 1
                print("FAILED", futures[future], traceback.format_exc(), flush=True)
    raise SystemExit(1 if failed else 0)
