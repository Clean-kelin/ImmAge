"""Stage 2: nested CV for elastic-net models A-E in ten organs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import traceback

from common import ORGANS, RESULTS, ages, config, folds, organ_data, split_positions
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from clock.features import FeatureBuilder
from clock.modeling import en_fit, select_en

OUT = RESULTS / "02_models"
BASE = ["pb_en", "celltype_en", "joint_en", "composition_en"]


def tune(parts, settings):
    """Pick the grid point with the lowest pooled inner MAE; ties favor stronger penalties."""
    grid = []
    for alpha in settings["alphas"]:
        for ratio in settings["l1_ratios"]:
            errors = []
            for xt, yt, xv, yv in parts:
                model, ok = en_fit(xt, yt, alpha, ratio, settings)
                if not ok:
                    raise RuntimeError(("not converged", alpha, ratio))
                errors.extend(np.abs(model.predict(xv) - yv))
            grid.append((float(np.mean(errors)), -alpha, -ratio))
    loss, alpha, ratio = min(grid)
    return -alpha, -ratio, loss


def composition(builder):
    return np.array([i for i, row in enumerate(builder.features) if row["branch"] == "composition"])


def matched_inputs(data, tissue, joint, fit, valid, with_composition):
    """Whole-tissue expression on D's deduplicated genes, optionally with D's CLR columns."""
    expression = sorted({row["gene_id"] for row in joint.features if row["branch"] == "expression"})
    index = pd.Index(data.genes).get_indexer(expression)
    x = tissue[:, index]
    if with_composition:
        cols = composition(joint)
        x = np.column_stack([x, joint.raw_transform(data, np.arange(len(data.mice)))[:, cols]])
    scaler = StandardScaler().fit(x[fit])
    return scaler.transform(x[fit]), scaler.transform(x[valid]), expression


def run_organ(organ):
    target = OUT / organ / "predictions.csv"
    if target.exists():
        return organ, "reused"
    (OUT / organ).mkdir(parents=True, exist_ok=True)
    cfg, frame = config(), folds()
    data = organ_data(organ)
    y = ages().reindex(data.mice).to_numpy(float)
    tissue = np.log1p(1e6 * data.total_counts / data.total_library[:, None])
    predictions, selected, panels = [], [], []
    for (r, f), _ in frame.groupby(["repeat", "outer_fold"]):
        train, test, inner = split_positions(data, frame, r, f)
        fold_store = {}
        for name in BASE:
            params, _, _ = select_en(data, y, train, inner, name, cfg)
            builder = FeatureBuilder(cfg["features"], name).fit(data, train, y)
            model, ok = en_fit(builder.transform(data, train), y[train], params["alpha"], params["l1_ratio"], cfg["en"])
            assert ok
            pred = model.predict(builder.transform(data, test))
            predictions.extend((organ, name, r, f, data.mice[m], y[m], p) for m, p in zip(test, pred))
            selected.append(dict(model=name, repeat=r, outer_fold=f, **params))
            if name == "joint_en":
                x_ref, x_test = builder.transform(data, train), builder.transform(data, test)
                local = (x_test - x_ref.mean(0)) * model.coef_
                table = builder.feature_table()
                fold_store.update(d_local=local, d_test=data.mice[test].astype(str), d_branch=table.branch.to_numpy(str), d_type=table.cell_type.to_numpy(str),
                                  d_gene=table.gene_id.fillna("").to_numpy(str), d_symbol=table.gene_symbol.fillna("").to_numpy(str), d_coef=model.coef_)
        labels = sorted(set(inner))
        for key, with_comp, label in (("B", False, "matched_pb_en"), ("E", True, "matched_pb_composition_en")):
            parts = []
            for k in labels:
                fit, valid = train[inner != k], train[inner == k]
                joint = FeatureBuilder(cfg["features"], "joint_en").fit(data, fit, y)
                xt, xv, genes = matched_inputs(data, tissue, joint, fit, valid, with_comp)
                parts.append((xt, y[fit], xv, y[valid]))
                if not with_comp:
                    panels.append(dict(repeat=r, outer_fold=f, inner_fold=k, train=data.mice[fit].tolist(), validation=data.mice[valid].tolist(), n_genes=len(genes), genes=genes))
            alpha, ratio, loss = tune(parts, cfg["en"])
            joint = FeatureBuilder(cfg["features"], "joint_en").fit(data, train, y)
            xt, xv, genes = matched_inputs(data, tissue, joint, train, test, with_comp)
            model, ok = en_fit(xt, y[train], alpha, ratio, cfg["en"])
            assert ok
            pred = model.predict(xv)
            predictions.extend((organ, label, r, f, data.mice[m], y[m], p) for m, p in zip(test, pred))
            selected.append(dict(model=label, repeat=r, outer_fold=f, alpha=alpha, l1_ratio=ratio, inner_mae=loss))
            if not with_comp:
                panels.append(dict(repeat=r, outer_fold=f, inner_fold=0, train=data.mice[train].tolist(), validation=data.mice[test].tolist(), n_genes=len(genes), genes=genes))
                scale = StandardScaler().fit(tissue[np.ix_(train, pd.Index(data.genes).get_indexer(genes))])
                coef = model.coef_ / scale.scale_
                fold_store.update(b_genes=np.array(genes), b_coef=coef, b_intercept=model.intercept_ - scale.mean_ @ coef)
        np.savez_compressed(OUT / organ / f"r{r}_f{f}.npz", **fold_store)
    pd.DataFrame(selected).to_csv(OUT / organ / "selected.csv", index=False)
    pd.DataFrame(panels).to_json(OUT / organ / "matched_panels.jsonl.gz", orient="records", lines=True, compression="gzip")
    pd.DataFrame(predictions, columns=["organ", "model", "repeat", "outer_fold", "mouse_id", "true_age", "predicted_age"]).to_csv(target.with_suffix(".tmp"), index=False)
    target.with_suffix(".tmp").replace(target)
    return organ, "done"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--organs", nargs="+", default=ORGANS)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run_organ, o): o for o in args.organs}
        for job in as_completed(jobs):
            try:
                print(*job.result(), flush=True)
            except Exception:
                failed += 1
                print("FAILED", jobs[job], traceback.format_exc(), flush=True)
    raise SystemExit(1 if failed else 0)
