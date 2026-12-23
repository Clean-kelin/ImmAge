"""Protocol amendment 1: retuned sufficiency arms and an age-correlation comparator."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib
import traceback

from common import ARTIFACTS, ORGANS, RESULTS, ages, config, folds
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from clock.modeling import en_fit

bridge = importlib.import_module("09_bridge")
OUT = RESULTS / "01_bridge_retuned"


def tuned_predict(raw, y, train, inner, test, keep, settings):
    """Pick alpha and L1 ratio on the inner folds with the project's tie rule."""
    parts = []
    for label in sorted(set(inner)):
        fit, valid = train[inner != label], train[inner == label]
        scaler = StandardScaler().fit(raw[np.ix_(fit, keep)])
        parts.append((scaler.transform(raw[np.ix_(fit, keep)]), y[fit], scaler.transform(raw[np.ix_(valid, keep)]), y[valid]))
    grid = []
    for alpha in settings["alphas"]:
        for ratio in settings["l1_ratios"]:
            errors, good = [], True
            for xt, yt, xv, yv in parts:
                model, ok = en_fit(xt, yt, alpha, ratio, settings)
                good &= bool(ok)
                errors.extend(np.abs(model.predict(xv) - yv))
            if good:
                grid.append((float(np.mean(errors)), -alpha, -ratio))
    _, alpha, ratio = min(grid)
    scaler = StandardScaler().fit(raw[np.ix_(train, keep)])
    model, ok = en_fit(scaler.transform(raw[np.ix_(train, keep)]), y[train], -alpha, -ratio, settings)
    return model.predict(scaler.transform(raw[np.ix_(test, keep)])), bool(ok), -alpha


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
    panels = pd.read_json(bridge.PANELS / organ / "matched_panels.jsonl.gz", lines=True).query("inner_fold==0")
    chosen = pd.read_csv(bridge.PANELS / organ / "selected.csv").query("model=='matched_pb_en'").set_index(["repeat", "outer_fold"])
    d = pd.read_csv(bridge.D_FOLDS / f"{organ}.folds.csv.gz", usecols=["gene_id", "mean_coef", "repeat", "outer_fold"])
    records = []
    for row in panels.itertuples():
        r, f = int(row.repeat), int(row.outer_fold)
        split = frame[(frame["repeat"] == r) & (frame.outer_fold == f)]
        train_rows = split[split.role == "train"]
        train = index.get_indexer(train_rows.mouse_id)
        test = index.get_indexer(split[split.role == "test"].mouse_id)
        inner = train_rows.inner_fold.to_numpy()
        panel = names.get_indexer(row.genes)
        order = np.sort(panel)
        params = chosen.loc[(r, f)]
        part = d[(d["repeat"] == r) & (d.outer_fold == f)]
        score = part.assign(value=part.mean_coef.abs()).groupby("gene_id").value.sum()
        score = score[score > 1e-12].reindex(names[panel]).dropna().sort_index().sort_values(ascending=False, kind="stable")
        ranked = names.get_indexer(score.index)
        x = raw[np.ix_(train, order)]
        xc, yc = x - x.mean(0), y[train] - y[train].mean()
        denominator = np.sqrt((xc ** 2).sum(0) * (yc ** 2).sum())
        correlation = np.divide(np.abs(yc @ xc), denominator, out=np.zeros(len(order)), where=denominator > 0)
        by_age = order[np.lexsort((names[order].to_numpy().astype(str), -correlation))]
        rng = np.random.default_rng([bridge.SEED, ORGANS.index(organ), r, f])

        def add(k, arm, draw, keep, tuned):
            if tuned:
                pred, ok, alpha = tuned_predict(raw, y, train, inner, test, keep, settings)
            else:
                pred, ok = bridge.fit_predict(raw, y, train, test, keep, params, settings)
                alpha = float(params.alpha)
            records.extend((organ, r, f, index[m], y[m], k, arm, draw, p, ok, alpha) for m, p in zip(test, pred))

        for k in bridge.TOPK:
            pick = ranked[:k]
            add(k, "keep_D", -1, np.sort(pick), True)
            add(k, "keep_age", -1, np.sort(by_age[:k]), True)
            add(k, "remove_age", -1, np.setdiff1d(panel, by_age[:k]), False)
            for draw in range(bridge.RANDOM_DRAWS):
                random_set, _ = bridge.matched_random(np.searchsorted(order, pick), np.arange(len(order)), x, rng)
                add(k, "keep_random", draw, np.sort(order[random_set]), True)
    out = pd.DataFrame(records, columns=["organ", "repeat", "outer_fold", "mouse_id", "true_age", "k", "arm", "draw",
                                         "predicted_age", "converged", "alpha"])
    out.to_csv(target, index=False, compression="gzip")
    return organ, "done"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--organs", nargs="+", default=ORGANS)
    parser.add_argument("--workers", type=int, default=8)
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
