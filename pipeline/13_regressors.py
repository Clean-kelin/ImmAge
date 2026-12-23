"""Alternative regressors on B's archived nested gene panels."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import traceback
import warnings

from common import ARTIFACTS, ORGANS, RESULTS, ages, folds
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

PANELS = RESULTS / "02_models"
OUT = RESULTS / "05_regressors"
SEED = 1102
GRIDS = {
    "Ridge": [dict(alpha=float(a)) for a in np.logspace(-2, 6, 9)],
    "PLS": [dict(n_components=n) for n in (1, 2, 3, 4, 6, 8)],
    "RandomForest": [dict(max_features=m, min_samples_leaf=l) for m in ("sqrt", .1, .33) for l in (1, 2, 3)],
    "GradientBoosting": [dict(learning_rate=r, max_depth=d) for r in (.01, .05, .1) for d in (1, 2)],
}


def build(name, params):
    if name == "Ridge":
        return Ridge(**params)
    if name == "PLS":
        return PLSRegression(scale=False, **params)
    if name == "RandomForest":
        return RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=1, **params)
    return GradientBoostingRegressor(n_estimators=300, subsample=.8, max_features="sqrt", random_state=SEED, **params)


def fit_predict(name, params, xt, yt, xv):
    if name == "PLS" and params["n_components"] > min(xt.shape[0] - 1, xt.shape[1]):
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.ravel(build(name, params).fit(xt, yt).predict(xv))


def run_organ(organ):
    target = OUT / f"{organ}.csv.gz"
    if target.exists():
        return organ, "reused"
    frame = folds()
    mice = sorted(set(frame.mouse_id))
    index = pd.Index(mice)
    y = ages().reindex(mice).to_numpy(float)
    with np.load(ARTIFACTS / f"pseudobulk/{organ}.npz") as z:
        selected = np.isin(z["mouse_id"], mice)
        rows, counts, library = z["mouse_id"][selected], z["counts"][selected], z["library_size"][selected]
        names = pd.Index(z["gene_id"])
    raw = np.stack([np.log1p(1e6 * counts[rows == m].sum(0) / library[rows == m].sum()) for m in mice])
    panels = pd.read_json(PANELS / organ / "matched_panels.jsonl.gz", lines=True)
    records, chosen = [], []
    for (r, f), group in panels.groupby(["repeat", "outer_fold"]):
        def matrices(row):
            keep = names.get_indexer(row.genes)
            a, b = index.get_indexer(row.train), index.get_indexer(row.validation)
            scaler = StandardScaler().fit(raw[np.ix_(a, keep)])
            return scaler.transform(raw[np.ix_(a, keep)]), y[a], scaler.transform(raw[np.ix_(b, keep)]), y[b], b
        inner = [matrices(row) for row in group[group.inner_fold > 0].itertuples()]
        assert len(inner) == 3
        outer, = [matrices(row) for row in group[group.inner_fold == 0].itertuples()]
        for name, grid in GRIDS.items():
            scores = []
            for position, params in enumerate(grid):
                errors = []
                for xt, yt, xv, yv, _ in inner:
                    pred = fit_predict(name, params, xt, yt, xv)
                    if pred is None:
                        errors = None
                        break
                    errors.extend(np.abs(pred - yv))
                if errors is not None:
                    scores.append((float(np.mean(errors)), position))
            _, best = min(scores)
            pred = fit_predict(name, grid[best], outer[0], outer[1], outer[2])
            chosen.append(dict(organ=organ, repeat=r, outer_fold=f, model=name, params=str(grid[best])))
            records.extend((organ, name, r, f, index[m], y[m], p) for m, p in zip(outer[4], pred))
    pd.DataFrame(chosen).to_csv(OUT / f"{organ}.params.csv", index=False)
    pd.DataFrame(records, columns=["organ", "model", "repeat", "outer_fold", "mouse_id", "true_age", "predicted_age"]).to_csv(
        target, index=False, compression="gzip")
    return organ, "done"


def summarize():
    new = pd.concat([pd.read_csv(OUT / f"{o}.csv.gz", dtype={"mouse_id": str}) for o in ORGANS], ignore_index=True)
    old = pd.concat([pd.read_csv(PANELS / o / "predictions.csv", dtype={"mouse_id": str}) for o in ORGANS])
    old = old[old.model == "matched_pb_en"].assign(model="B_ElasticNet")
    d = pd.concat([new, old[new.columns]], ignore_index=True)
    d["ae"] = (d.predicted_age - d.true_age).abs()
    wide = d.groupby(["organ", "mouse_id", "model"]).ae.mean().unstack("model")
    mice = sorted(d.mouse_id.unique())
    age = ages().reindex(mice).to_numpy()
    rng = np.random.default_rng(SEED)
    draws = np.zeros((10000, len(mice)), dtype=int)
    for value in np.unique(age):
        where = np.flatnonzero(age == value)
        draws[:, where] = rng.choice(where, size=(10000, len(where)), replace=True)
    rows = []
    for name in GRIDS:
        delta = (wide[name] - wide["B_ElasticNet"]).unstack("organ").loc[mice, ORGANS].to_numpy()
        boot = delta[draws].mean(1)
        macro = boot.mean(1)
        rows.append(dict(model=name, organ="macro", mae=wide[name].groupby("organ").mean().mean(),
                         mae_B=wide["B_ElasticNet"].groupby("organ").mean().mean(), delta=delta.mean(),
                         low=np.quantile(macro, .025), high=np.quantile(macro, .975)))
        for j, organ in enumerate(ORGANS):
            rows.append(dict(model=name, organ=organ, mae=wide.loc[organ, name].mean(), mae_B=wide.loc[organ, "B_ElasticNet"].mean(),
                             delta=delta[:, j].mean(), low=np.quantile(boot[:, j], .025), high=np.quantile(boot[:, j], .975)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "summary.csv", index=False)
    print(out[out.organ == "macro"].drop(columns="organ").round(3).to_string(index=False))
    part = out[out.organ != "macro"]
    print(part.assign(better=part.high < 0, worse=part.low > 0).groupby("model")[["better", "worse"]].sum().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_organ, o): o for o in ORGANS}
        for future in as_completed(futures):
            try:
                print(*future.result(), flush=True)
            except Exception:
                failed += 1
                print("FAILED", futures[future], traceback.format_exc(), flush=True)
    if failed:
        raise SystemExit(1)
    summarize()
