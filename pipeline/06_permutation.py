"""Full D candidate pipeline under true (perm 0) or within-sex permuted ages."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import traceback

from common import ORGANS, RESULTS, config, folds, master, organ_data, split_positions
import numpy as np
import pandas as pd

from clock.features import FeatureBuilder
from clock.modeling import en_fit, select_en, stratified_draw

OUT = RESULTS / "02_candidate_pipeline_v2"
MEMBERS = 50
PERM_SEED = 20261122


def permuted_ages(perm):
    """Permute ages between mice of the same sex; every organ sees the same labels."""
    table = master().drop_duplicates("mouse_id").set_index("mouse_id")[["age_months", "sex"]].sort_index()
    if perm == 0:
        return table.age_months
    rng = np.random.default_rng([PERM_SEED, perm])
    out = table.age_months.copy()
    for _, group in table.groupby("sex"):
        out.loc[group.index] = rng.permutation(group.age_months.to_numpy())
    return out


def run_organ(task):
    perm, organ = task
    target = OUT / f"perm_{perm:04d}" / f"{organ}.csv.gz"
    if target.exists():
        return perm, organ, "reused"
    cfg, frame = config(), folds()
    data = organ_data(organ)
    age = permuted_ages(perm)
    y = age.reindex(data.mice).to_numpy(float)
    age_of = dict(zip(data.mice, y))
    records, fold_rows, errors = {}, [], []
    for (r, f), _ in frame.groupby(["repeat", "outer_fold"]):
        train, test, inner = split_positions(data, frame, r, f)
        params, _, _ = select_en(data, y, train, inner, "joint_en", cfg)
        panel = FeatureBuilder(cfg["features"], "joint_en").fit(data, train, y)
        model, ok = en_fit(panel.transform(data, train), y[train], params["alpha"], params["l1_ratio"], cfg["en"])
        assert ok
        errors.extend(np.abs(model.predict(panel.transform(data, test)) - y[test]).tolist())
        table = panel.feature_table()
        coefs = np.zeros((MEMBERS, len(table)))
        mice = data.mice[train].tolist()
        for b in range(MEMBERS):
            draw = stratified_draw(mice, age_of, cfg["ensemble"]["seed"] + r * 100000 + f * 1000 + b)
            idx = np.array([data.mouse_position[m] for m in draw])
            member = FeatureBuilder(cfg["features"], "joint_en").fit_fixed_panel(data, idx, panel)
            fitted, ok = en_fit(member.transform(data, idx), y[idx], params["alpha"], params["l1_ratio"], cfg["en"])
            assert ok
            coefs[b] = fitted.coef_
        nonzero = np.abs(coefs) > 1e-12
        for j, row in enumerate(table.itertuples()):
            if row.branch != "expression":
                continue
            key = (row.cell_type, row.gene_id, row.gene_symbol)
            rec = records.setdefault(key, [0, 0., 0, 0])
            rec[0] += 1
            rec[1] += nonzero[:, j].mean()
            rec[2] += int((coefs[:, j] > 1e-12).sum())
            rec[3] += int((coefs[:, j] < -1e-12).sum())
        if perm == 0:
            part = table.loc[table.branch == "expression", ["cell_type", "gene_id", "gene_symbol"]].copy()
            where = part.index.to_numpy()
            part["mean_coef"] = coefs[:, where].mean(0)
            part["nonzero_frequency"] = nonzero[:, where].mean(0)
            part["repeat"], part["outer_fold"] = r, f
            fold_rows.append(part)
    out = pd.DataFrame([(*k, *v) for k, v in records.items()],
                       columns=["cell_type", "gene_id", "gene_symbol", "folds_in_panel", "nonzero_sum", "positive", "negative"])
    out.insert(0, "organ", organ)
    n_nonzero = out.positive + out.negative
    out["panel_frequency"] = out.folds_in_panel / 20
    # Integer counts keep rule boundaries such as 800/1000 exact.
    out["nonzero_all"] = n_nonzero / (20 * MEMBERS)
    out["nonzero_conditional"] = n_nonzero / (out.folds_in_panel * MEMBERS)
    out["sign_consistency"] = np.divide(out[["positive", "negative"]].max(axis=1), n_nonzero,
                                        out=np.full(len(out), np.nan), where=n_nonzero > 0)
    out["strict"] = (out.panel_frequency >= .8) & (out.nonzero_conditional >= .8) & (out.sign_consistency >= .95)
    out["expanded"] = (out.panel_frequency >= .8) & (out.nonzero_all >= .5) & (out.sign_consistency >= .9)
    target.parent.mkdir(parents=True, exist_ok=True)
    kept = out if perm == 0 else out[out.strict | out.expanded]
    kept.to_csv(target.with_suffix(".tmp.gz"), index=False, compression="gzip")
    target.with_suffix(".tmp.gz").replace(target)
    pd.DataFrame({"organ": [organ], "perm": [perm], "d_mae": [np.mean(errors)], "n_panel_features": [len(out)]}).to_csv(
        target.parent / f"{organ}.meta.csv", index=False)
    if perm == 0:
        pd.concat(fold_rows).to_csv(target.parent / f"{organ}.folds.csv.gz", index=False, compression="gzip")
    return perm, organ, "done"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int, default=0)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    tasks = [(p, o) for p in range(args.first, args.last + 1) for o in ORGANS]
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_organ, t): t for t in tasks}
        for future in as_completed(futures):
            try:
                print(*future.result(), flush=True)
            except Exception:
                failed += 1
                print("FAILED", futures[future], traceback.format_exc(), flush=True)
    raise SystemExit(1 if failed else 0)
