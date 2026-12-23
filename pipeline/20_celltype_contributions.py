"""Stage 20: CTC contributions summed by cell type, keeping the composition features that stage 3 drops (Fig. 6a,b).

Repeats the stage-3 ensembles (same draws, panels and hyperparameters) and checks that the expression features
reproduce stage 3 before writing cell-type totals and per-mouse net contributions.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import traceback

from common import ORGANS, RESULTS, ages, config, folds, organ_data, split_positions
import numpy as np
import pandas as pd

from clock.features import FeatureBuilder
from clock.modeling import en_fit, stratified_draw

OUT = RESULTS / "20_celltype_contributions"
ATTR = RESULTS / "03_attribution"
MODELS = RESULTS / "02_models"
MEMBERS = 50


def run_organ(organ):
    cfg, frame = config(), folds()
    data = organ_data(organ)
    y = ages().reindex(data.mice).to_numpy(float)
    age_of = dict(zip(data.mice, y))
    chosen = pd.read_csv(MODELS / organ / "selected.csv").query("model=='joint_en'").set_index(["repeat", "outer_fold"])
    keys = list(frame.groupby(["repeat", "outer_fold"]).groups)
    index, panels = {}, {}
    for r, f in keys:
        train, _, _ = split_positions(data, frame, r, f)
        panel = FeatureBuilder(cfg["features"], "joint_en").fit(data, train, y)
        table = panel.feature_table()
        ids = [index.setdefault((row.branch, row.cell_type, row.gene_id), len(index)) for row in table.itertuples()]
        panels[(r, f)] = (panel, np.array(ids))
    p = len(index)
    mouse_pos = {m: i for i, m in enumerate(data.mice)}
    signed = np.zeros((len(data.mice), p))
    in_panel = np.zeros(p, dtype=np.int64)
    for r, f in keys:
        train, test, _ = split_positions(data, frame, r, f)
        panel, ids = panels[(r, f)]
        params = chosen.loc[(r, f)]
        mice = data.mice[train].tolist()
        values = np.zeros((MEMBERS, len(test), len(ids)))
        for b in range(MEMBERS):
            draw = stratified_draw(mice, age_of, cfg["ensemble"]["seed"] + r * 100000 + f * 1000 + b)
            idx = np.array([data.mouse_position[m] for m in draw])
            member = FeatureBuilder(cfg["features"], "joint_en").fit_fixed_panel(data, idx, panel)
            model, ok = en_fit(member.transform(data, idx), y[idx], params.alpha, params.l1_ratio, cfg["en"])
            assert ok, (organ, r, f, b)
            reference = member.transform(data, train).mean(0)
            values[b] = (member.transform(data, test) - reference) * model.coef_
        in_panel[ids] += 1
        signed[np.ix_([mouse_pos[m] for m in data.mice[test]], ids)] += values.mean(0) / 5
    keys_ = list(index)
    features = pd.DataFrame(keys_, columns=["branch", "cell_type", "gene_id"])
    features["importance"] = np.abs(signed).mean(0)
    features["panel_frequency"] = in_panel / 20
    # Stage-3 expression importances must be reproduced exactly.
    old = pd.read_csv(ATTR / organ / "features.csv.gz")
    check = features[features.branch == "expression"].merge(old[["cell_type", "gene_id", "importance_abs_after_repeat_average"]], on=["cell_type", "gene_id"], validate="one_to_one")
    gap = float((check.importance - check.importance_abs_after_repeat_average).abs().max())
    assert len(check) == len(old) and gap < 1e-9, (organ, len(check), len(old), gap)
    eligible = features[features.panel_frequency >= .8]
    totals = eligible.groupby(["cell_type", "branch"]).agg(importance=("importance", "sum"), n_features=("importance", "size")).reset_index()
    totals.insert(0, "organ", organ)
    net = pd.DataFrame(signed, index=data.mice).T.groupby([features.cell_type, features.branch]).sum().T
    net = net.stack([0, 1], future_stack=True).rename("net_months").reset_index()
    net.columns = ["mouse_id", "cell_type", "branch", "net_months"]
    net.insert(0, "organ", organ)
    net["age"] = net.mouse_id.map(age_of)
    (OUT / organ).mkdir(parents=True, exist_ok=True)
    totals.to_csv(OUT / organ / "celltype_totals.csv", index=False)
    net.to_csv(OUT / organ / "mouse_net.csv", index=False)
    return organ, f"stage-3 gap {gap:.1e}"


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
    if not failed:
        pd.concat([pd.read_csv(OUT / o / "celltype_totals.csv") for o in args.organs]).to_csv(OUT / "celltype_totals.csv", index=False)
        pd.concat([pd.read_csv(OUT / o / "mouse_net.csv") for o in args.organs]).to_csv(OUT / "mouse_net.csv.gz", index=False)
    raise SystemExit(1 if failed else 0)
