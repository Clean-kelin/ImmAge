"""Independent halves for all ten organs, using the archived splits and member seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import traceback

from common import ORGANS, REFERENCE, RESULTS, config, folds, master
import numpy as np
import pandas as pd

from clock.data import load_organ
from clock.features import FeatureBuilder
from clock.modeling import en_fit, select_en, stratified_draw

OUT = RESULTS / "04_independent_halves"
OLD = REFERENCE / "outputs/20261119_independent_half_stability"
SEEDS = range(20261119, 20261124)
METHODS = ["original", "bootstrap"]


def schedule():
    """Five age-balanced splits into disjoint halves of 16 mice."""
    table = master()
    cohort = set(folds().mouse_id)
    frame = table[table.organ.isin(["Kidney", "gWAT"]) & table.mouse_id.isin(cohort)].pivot(index="mouse_id", columns="organ", values="age_months")
    assert len(frame) == 32 and frame.Kidney.equals(frame.gWAT)
    records = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        halves = [[], []]
        for age, group in frame.groupby("Kidney"):
            mice = rng.permutation(group.index)
            for side in range(2):
                halves[side].extend((m, age) for m in mice[side::2])
        for side, members in zip("AB", halves):
            for j, (m, age) in enumerate(members):
                records.append((seed, side, m, age, j % 3 + 1))
    return pd.DataFrame(records, columns=["seed", "half", "mouse_id", "age", "inner_fold"])


def analyze(args):
    organ, seed, side, group = args
    folder = OUT / organ / f"{seed}_{side}"
    if (folder / "done.json").exists():
        return organ, seed, side, "reused"
    folder.mkdir(exist_ok=True, parents=True)
    cfg = config()
    mice = group.mouse_id.tolist()
    data = load_organ(organ, mice)
    y = group.age.to_numpy(float)
    pos = np.arange(len(mice))
    params, _, _ = select_en(data, y, pos, group.inner_fold.to_numpy(), "joint_en", cfg)
    template = FeatureBuilder(cfg["features"], "joint_en").fit(data, pos, y)
    features = template.feature_table()
    members = cfg["ensemble"]["members"]
    local = np.zeros((16, len(features)))
    slopes = np.zeros(len(features))
    age = dict(zip(mice, y))
    errors = []
    for k in range(members + 1):
        if k == 0:
            panel, train = template, pos
        else:
            draw = stratified_draw(mice, age, seed * 1000 + (side == "B") * 100 + k)
            train = np.array([data.mouse_position[m] for m in draw])
            panel = FeatureBuilder(cfg["features"], "joint_en").fit_fixed_panel(data, train, template)
            assert panel.entries == template.entries
        x = panel.transform(data, pos)
        model, ok = en_fit(x[train], y[train], params["alpha"], params["l1_ratio"], cfg["en"])
        assert ok
        contributions = (x - x.mean(0)) * model.coef_
        pred = model.predict(x)
        errors.append(float(np.max(abs(contributions.sum(1) + pred.mean() - pred))))
        slope = model.coef_ / panel.scaler.scale_
        if k == 0:
            first, first_slope = contributions, slope
        else:
            local += contributions / members
            slopes += slope / members
    assert max(errors) < 1e-7
    expr = features.branch.eq("expression").to_numpy()
    table = features.loc[expr, ["cell_type", "gene_id", "gene_symbol"]].copy()
    for method, vals, slope in zip(METHODS, [first, local], [first_slope, slopes]):
        table[method] = abs(vals[:, expr]).mean(0)
        table[method + "_sign"] = np.sign(slope[expr])
    table.to_csv(folder / "pairs.csv.gz", index=False)
    (folder / "done.json").write_text(json.dumps(dict(params=params, n_expression=int(expr.sum()))))
    return organ, seed, side, "done"


def summarize(organs):
    rows = []
    for organ in organs:
        for seed in SEEDS:
            halves = [pd.read_csv(OUT / organ / f"{seed}_{s}" / "pairs.csv.gz").set_index(["cell_type", "gene_id"]) for s in "AB"]
            common_panel = len(halves[0].index.intersection(halves[1].index))
            for method in METHODS:
                tops = [h[h[method] > 1e-12].sort_index().sort_values(method, ascending=False, kind="stable").head(20) for h in halves]
                shared = tops[0].index.intersection(tops[1].index)
                same = int((tops[0].loc[shared, method + "_sign"] == tops[1].loc[shared, method + "_sign"]).sum())
                expected = len(tops[0]) * len(tops[1]) * common_panel / (len(halves[0]) * len(halves[1]))
                rows.append(dict(organ=organ, seed=seed, method=method, n_A=len(tops[0]), n_B=len(tops[1]), shared=len(shared),
                                 same_sign=same, panel_A=len(halves[0]), panel_B=len(halves[1]), panel_common=common_panel,
                                 expected_random=expected))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--organs", nargs="+", default=ORGANS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--check-archive", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    splits = schedule()
    splits.to_csv(OUT / "splits.csv", index=False)
    jobs = [(o, s, h, g) for o in args.organs for (s, h), g in splits.groupby(["seed", "half"])]
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(analyze, j): j[:3] for j in jobs}
        for future in as_completed(futures):
            try:
                print(*future.result(), flush=True)
            except Exception:
                failed += 1
                print("FAILED", futures[future], traceback.format_exc(), flush=True)
    if failed:
        raise SystemExit(1)
    result = summarize(args.organs)
    if args.check_archive:
        old = pd.read_csv(OLD / "overlap.csv").query("unit=='pairs'")
        merged = result.merge(old, on=["organ", "seed", "method"], suffixes=("", "_old"), validate="one_to_one")
        assert len(merged) == len(result) and merged.shared.eq(merged.shared_old).all(), "archive mismatch"
        print("ARCHIVE CHECK PASSED", len(merged), flush=True)
    else:
        result.to_csv(OUT / "overlap_all_organs.csv", index=False)
        print(result.groupby(["organ", "method"])[["shared", "expected_random"]].mean().round(2), flush=True)
