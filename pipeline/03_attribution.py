"""Stage 3: 50-member D ensembles, candidate statistics, repeatability and pathway ranks."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import traceback

from common import ORGANS, RESOURCES, RESULTS, ages, config, folds, organ_data, split_positions
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import rankdata

from clock.features import FeatureBuilder
from clock.modeling import en_fit, stratified_draw

OUT = RESULTS / "03_attribution"
MODELS = RESULTS / "02_models"
MEMBERS = 50
GROUPS = [1, 5, 10, 25]


def repeatability(values, seed):
    """Compare disjoint member groups on the same held-out mice."""
    rng = np.random.default_rng(seed)
    rows = []
    for size in GROUPS:
        stats = []
        for _ in range(1 if size == 1 else 20):
            groups = rng.permutation(MEMBERS).reshape(-1, size)
            scores = np.stack([abs(values[g].mean(0)).mean(0) for g in groups])
            norm = np.linalg.norm(scores, axis=1)
            unit = scores / norm[:, None]
            cosine = unit @ unit.T
            top = [set(np.argsort(-s, kind="stable")[:min(20, int((s > 1e-12).sum()))]) for s in scores]
            pairs = list(itertools.combinations(range(len(groups)), 2))
            stats.append([np.mean([cosine[i, j] for i, j in pairs]), np.mean([len(top[i] & top[j]) for i, j in pairs]), min(map(len, top))])
        mean = np.mean(stats, axis=0)
        rows.append((size, mean[0], mean[1], min(row[2] for row in stats)))
    return rows


def read_pathways():
    lines = (RESOURCES / "reactome_v98/mouse.gmt").read_text(encoding="utf8").splitlines()
    return {t: (name, set(genes)) for t, name, *genes in (line.split("\t") for line in lines)}


def pathway_ranks(organ, features, observed, member):
    """Rank pathways within each cell type, overall and in each of 50 resampled explanations."""
    terms = read_pathways()
    results = []
    for cell_type, group in features.groupby("cell_type"):
        ids = {s.split(".")[0]: i for i, s in enumerate(group.gene_id)}
        position = group.index.to_numpy()
        rows, cols, meta = [], [], []
        for term, (name, genes) in terms.items():
            hits = sorted(ids[g] for g in genes.intersection(ids))
            if 10 <= len(hits) <= 500:
                rows.extend([len(meta)] * len(hits))
                cols.extend(hits)
                top = sorted((i for i in hits if observed[position[i]] > 1e-12), key=lambda i: -observed[position[i]])
                total = sum(observed[position[i]] for i in top)
                meta.append(dict(organ=organ, cell_type=cell_type, pathway=term, pathway_name=name, K=len(hits), n_contributors=len(top),
                                 top_genes=";".join(group.iloc[i].gene_symbol for i in top[:5]), top1_share=observed[position[top[0]]] / total if top else 0))
        if not meta:
            continue
        z = pd.DataFrame(meta)
        matrix = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(z), len(group)))
        z["score"] = matrix @ observed[position] / z.K
        scores = (matrix @ member[:, position].T) / z.K.to_numpy()[:, None]
        cutoff = max(1, int(np.ceil(len(z) * .1)))
        z["rank"] = rankdata(-z.score, method="max")
        z["top_decile"] = (z["rank"] <= cutoff) & (z.score > 1e-12)
        ranks = rankdata(-scores, axis=0, method="max")
        z["member_top10_frequency"] = ((ranks <= cutoff) & (scores > 1e-12)).mean(axis=1)
        z["n_terms"] = len(z)
        results.append(z)
    return pd.concat(results, ignore_index=True)


def run_organ(organ):
    target = OUT / organ / "features.csv.gz"
    if target.exists():
        return organ, "reused"
    (OUT / organ).mkdir(parents=True, exist_ok=True)
    cfg, frame = config(), folds()
    data = organ_data(organ)
    y = ages().reindex(data.mice).to_numpy(float)
    age_of = dict(zip(data.mice, y))
    chosen = pd.read_csv(MODELS / organ / "selected.csv").query("model=='joint_en'").set_index(["repeat", "outer_fold"])
    keys = list(frame.groupby(["repeat", "outer_fold"]).groups)
    panels, index, symbols = {}, {}, {}
    for r, f in keys:
        train, _, _ = split_positions(data, frame, r, f)
        panel = FeatureBuilder(cfg["features"], "joint_en").fit(data, train, y)
        table = panel.feature_table()
        expr = table[table.branch == "expression"]
        for row in expr.itertuples():
            pair = (row.cell_type, row.gene_id)
            index.setdefault(pair, len(index))
            symbols[pair] = row.gene_symbol
        panels[(r, f)] = (panel, expr.index.to_numpy(), np.array([index[(a, b)] for a, b in zip(expr.cell_type, expr.gene_id)]))
    p = len(index)
    mouse_pos = {m: i for i, m in enumerate(data.mice)}
    member_sum = np.zeros((MEMBERS, len(data.mice), p))
    in_panel, nonzero, positive, negative = [np.zeros(p, dtype=np.int64) for _ in range(4)]
    prediction_abs = np.zeros(p)
    repeat_rows = []
    for r, f in keys:
        train, test, _ = split_positions(data, frame, r, f)
        panel, mask, ids = panels[(r, f)]
        params = chosen.loc[(r, f)]
        mice = data.mice[train].tolist()
        values = np.zeros((MEMBERS, len(test), len(mask)))
        for b in range(MEMBERS):
            draw = stratified_draw(mice, age_of, cfg["ensemble"]["seed"] + r * 100000 + f * 1000 + b)
            idx = np.array([data.mouse_position[m] for m in draw])
            member = FeatureBuilder(cfg["features"], "joint_en").fit_fixed_panel(data, idx, panel)
            model, ok = en_fit(member.transform(data, idx), y[idx], params.alpha, params.l1_ratio, cfg["en"])
            assert ok, (organ, r, f, b)
            reference = member.transform(data, train).mean(0)
            local = (member.transform(data, test) - reference) * model.coef_
            values[b] = local[:, mask]
            coef = model.coef_[mask]
            nonzero[ids] += np.abs(coef) > 1e-12
            positive[ids] += coef > 1e-12
            negative[ids] += coef < -1e-12
        in_panel[ids] += 1
        member_sum[np.ix_(np.arange(MEMBERS), [mouse_pos[m] for m in data.mice[test]], ids)] += values / 5
        prediction_abs[ids] += np.abs(values.mean(0)).sum(0)
        repeat_rows.extend((organ, r, f, *row) for row in repeatability(values, 20261120 + 100 * r + f))
    signed = member_sum.mean(0)
    observed = np.abs(signed).mean(0)
    pairs = list(index)
    features = pd.DataFrame({"organ": organ, "cell_type": [a for a, _ in pairs], "gene_id": [b for _, b in pairs], "gene_symbol": [symbols[x] for x in pairs],
                             "folds_in_panel": in_panel, "nonzero": nonzero, "positive": positive, "negative": negative,
                             "importance_mean_abs_per_prediction": prediction_abs / (len(keys) * 8), "importance_abs_after_repeat_average": observed})
    counted = features.positive + features.negative
    features["panel_frequency"] = features.folds_in_panel / 20
    features["nonzero_frequency_all_fold_members"] = counted / (20 * MEMBERS)
    features["nonzero_frequency_conditional_panel"] = counted / (features.folds_in_panel * MEMBERS)
    features["sign_consistency_nonzero"] = np.divide(features[["positive", "negative"]].max(axis=1), counted, out=np.full(p, np.nan), where=counted > 0)
    features["coefficient_direction"] = np.select([features.positive > features.negative, features.negative > features.positive], ["+", "-"], default="mixed_or_zero")
    features["strict"] = (features.panel_frequency >= .8) & (features.nonzero_frequency_conditional_panel >= .8) & (features.sign_consistency_nonzero >= .95)
    features["expanded"] = (features.panel_frequency >= .8) & (features.nonzero_frequency_all_fold_members >= .5) & (features.sign_consistency_nonzero >= .9) & (features.importance_mean_abs_per_prediction > 0)
    pathway = pathway_ranks(organ, features, observed, np.abs(member_sum).mean(1))
    pathway.to_csv(OUT / organ / "pathways.csv.gz", index=False)
    pd.DataFrame(repeat_rows, columns=["organ", "repeat", "fold", "members", "cosine", "top20_shared", "min_list_size"]).to_csv(OUT / organ / "repeatability.csv", index=False)
    np.savez_compressed(OUT / organ / "signed_contributions.npz", mouse_id=data.mice.astype(str), signed=signed)
    features.to_csv(target.with_suffix(".tmp.gz"), index=False)
    target.with_suffix(".tmp.gz").replace(target)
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
