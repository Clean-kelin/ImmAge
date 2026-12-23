"""Stage 5: model statistics, candidate inventory, B/D comparison and pathway tests."""
import argparse
from concurrent.futures import ProcessPoolExecutor

from common import ARTIFACTS, ORGANS, REFERENCE, RESOURCES, RESULTS, folds, master, organ_data
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import hypergeom, rankdata

OUT = RESULTS / "05_interpret"
SOURCE = RESULTS / "figure_source_data"
ATTR = RESULTS / "03_attribution"
MODEL_DIR = RESULTS / "02_models"
METRIC = "importance_abs_after_repeat_average"
PAIR = ["cell_type", "gene_id"]
COLUMNS = ["pb_en", "matched_pb_en", "celltype_en", "joint_en", "matched_pb_composition_en", "composition_en", "pseudocell_en", "flat_mil", "hierarchical_mil"]
SINGLE = ["pseudocell_en", "flat_mil", "hierarchical_mil"]
TOLERANCE = 1e-8


def bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    result = np.empty(len(p))
    if len(p):
        result[order] = np.minimum(1., np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1])
    return result


def sample_indices(ages, draws, seed, stratified):
    rng = np.random.default_rng(seed)
    ages = np.asarray(ages)
    if not stratified:
        return rng.integers(0, len(ages), size=(draws, len(ages)))
    return np.concatenate([rng.choice(idx, size=(draws, len(idx)), replace=True) for age in sorted(set(ages)) for idx in [np.flatnonzero(ages == age)]], axis=1)


def interval_family(differences, indices):
    """Simultaneous intervals from the maximum absolute studentized bootstrap deviation."""
    d = np.asarray(differences, float)
    observed = d.mean(0)
    bootstrap = d[indices].mean(1)
    se = bootstrap.std(0, ddof=1)
    equal = np.max(np.abs(d), axis=0) <= TOLERANCE
    active = (se > 1e-12) & ~equal
    critical = 0.
    if active.any():
        critical = float(np.quantile(np.max(np.abs((bootstrap[:, active] - observed[active]) / se[active]), axis=1), .95))
    low, high = np.quantile(bootstrap, [.025, .975], axis=0)
    sim_low, sim_high = observed - critical * se, observed + critical * se
    for values in (low, high, sim_low, sim_high):
        values[equal] = 0.
    return dict(delta_mae=observed, ci_low=low, ci_high=high, simultaneous_ci_low=sim_low, simultaneous_ci_high=sim_high, bootstrap_se=se)


def model_statistics(mode):
    new = pd.concat([pd.read_csv(MODEL_DIR / f"{o}/predictions.csv", dtype={"mouse_id": str}) for o in ORGANS], ignore_index=True)
    if mode == "frozen":
        single = pd.read_csv(REFERENCE / "outputs/20261118_seven_model_comparison/predictions.csv", dtype={"mouse_id": str})
        single = single[single.model.isin(SINGLE)]
    else:
        single = pd.concat([pd.read_csv(p, dtype={"mouse_id": str}) for o in ORGANS for p in sorted((RESULTS / "04_single_cell" / o).glob("r*_f*.csv"))], ignore_index=True)
    cols = ["organ", "model", "repeat", "outer_fold", "mouse_id", "true_age", "predicted_age"]
    data = pd.concat([new[cols], single[cols]], ignore_index=True)
    assert len(data) == 160 * 10 * 9, len(data)
    data["ae"] = (data.predicted_age - data.true_age).abs()
    data[cols].to_csv(OUT / "predictions.csv.gz", index=False)
    mae = data.groupby(["organ", "model"]).ae.mean().unstack().loc[ORGANS, COLUMNS]
    table = pd.concat([mae, mae.mean().to_frame("Mean").T]).rename_axis("organ").reset_index()
    table.to_csv(SOURCE / "Fig2_MAE.csv", index=False)
    meta = data.drop_duplicates("mouse_id").set_index("mouse_id").true_age.sort_index()
    indices = sample_indices(meta.to_numpy(), 10000, 1102, True)
    wide = data.groupby(["mouse_id", "organ", "model"]).ae.mean().unstack(["organ", "model"]).loc[meta.index]
    rows = []
    for family in ([("matched_pb_en", "pb_en"), ("celltype_en", "matched_pb_en"), ("joint_en", "celltype_en")],
                   [("matched_pb_composition_en", "matched_pb_en"), ("matched_pb_composition_en", "joint_en")]):
        labels = [(o, a, b) for o in ORGANS for a, b in family]
        diff = np.column_stack([wide[(o, a)] - wide[(o, b)] for o, a, b in labels])
        part = pd.DataFrame(labels, columns=["organ", "candidate", "reference"])
        for key, value in interval_family(diff, indices).items():
            part[key] = value
        rows.append(part)
    pd.concat(rows, ignore_index=True).to_csv(SOURCE / "Fig2_contrasts.csv", index=False)


def inventory():
    features = pd.concat([pd.read_csv(ATTR / f"{o}/features.csv.gz") for o in ORGANS], ignore_index=True)
    features["rank_in_organ_branch"] = features.groupby("organ")[METRIC].rank(ascending=False, method="min").astype(int)
    features.to_csv(OUT / "expression_all.csv.gz", index=False)
    cand = features[features.strict | features.expanded].copy()
    train = folds().query("role=='train'")
    cohort = set(train.mouse_id)
    counts = pd.read_csv(ARTIFACTS / "tables/main_celltype_counts.csv", dtype={"mouse_id": str})
    counts = counts[counts.mouse_id.isin(cohort) & counts.organ.isin(ORGANS)]
    types = counts.pivot_table(index=["organ", "cell_type"], columns="mouse_id", values="n_cells", fill_value=0)
    support = pd.DataFrame({"mice_observed": types.gt(0).sum(axis=1), "mice_ge20": types.ge(20).sum(axis=1)})
    support["qualified_folds"] = 0
    for _, part in train.groupby(["repeat", "outer_fold"]):
        support["qualified_folds"] += types[part.mouse_id].ge(20).sum(axis=1).ge(12).astype(int)
    pairs = cand[PAIR + ["gene_symbol"]].drop_duplicates()
    table = pairs.merge(pd.DataFrame({"organ": ORGANS}), how="cross").merge(support.reset_index(), on=["organ", "cell_type"], how="left", validate="many_to_one")
    for col in support:
        table[col] = table[col].fillna(0).astype(int)
    keep = ["organ"] + PAIR + ["folds_in_panel", "strict", "expanded", METRIC, "rank_in_organ_branch", "coefficient_direction"]
    table = table.merge(features[keep], on=["organ"] + PAIR, how="left", validate="one_to_one")
    table["folds_in_panel"] = table.folds_in_panel.fillna(0).astype(int)
    table["state"] = np.select([table.strict.eq(True), table.expanded.eq(True), table.folds_in_panel.ge(16), table.folds_in_panel.gt(0), table.qualified_folds.gt(0)], [5, 4, 3, 2, 1], default=0)
    table.to_csv(SOURCE / "Fig5_complete_opportunities.csv", index=False)
    stats = table.assign(hit=table.strict.eq(True) | table.expanded.eq(True), adequate=table.folds_in_panel.ge(16), in_panel=table.folds_in_panel.gt(0), qualified=table.qualified_folds.gt(0)).groupby(PAIR).agg(
        organs_with_type_qualified=("qualified", "sum"), organs_pair_in_panel=("in_panel", "sum"), organs_pair_in_16plus_folds=("adequate", "sum"), organs_pair_candidate=("hit", "sum")).reset_index()
    cand = cand.merge(stats, on=PAIR, validate="many_to_one")
    cand.to_csv(OUT / "expression_candidates.csv", index=False)
    return features, cand


def compare_organ(task):
    """Signed held-out gene contributions for B, single-fit D and ensemble D."""
    organ, part = task
    data = organ_data(organ)
    mice = pd.Index(data.mice)
    genes = pd.Index(sorted(part.gene_id.unique()))
    raw_index = pd.Index(data.genes).get_indexer(genes)
    x = np.log1p(1e6 * data.total_counts[:, raw_index] / data.total_library[:, None])
    b, d = np.zeros_like(x), np.zeros_like(x)
    frame = folds()
    for (r, f), split in frame.groupby(["repeat", "outer_fold"]):
        train = mice.get_indexer(split[split.role == "train"].mouse_id)
        with np.load(MODEL_DIR / organ / f"r{r}_f{f}.npz") as z:
            test = mice.get_indexer(z["d_test"].astype(str))
            sel = genes.get_indexer(z["b_genes"].astype(str))
            assert (sel >= 0).all()
            b[np.ix_(test, sel)] += (x[np.ix_(test, sel)] - x[np.ix_(train, sel)].mean(0)) * z["b_coef"] / 5
            expression = z["d_branch"].astype(str) == "expression"
            positions = genes.get_indexer(z["d_gene"].astype(str)[expression])
            local = z["d_local"][:, expression]
            for i, row in zip(test, local):
                d[i] += np.bincount(positions, weights=row, minlength=len(genes)) / 5
    with np.load(ATTR / organ / "signed_contributions.npz") as z:
        assert z["mouse_id"].astype(str).tolist() == mice.tolist()
        signed = z["signed"]
    source = pd.read_csv(ATTR / organ / "features.csv.gz")
    positions = genes.get_indexer(source.gene_id)
    ensemble = np.stack([np.bincount(positions, weights=row, minlength=len(genes)) for row in signed])
    symbol = source.drop_duplicates("gene_id").set_index("gene_id").gene_symbol
    out = pd.DataFrame({"organ": organ, "gene_id": genes, "gene_symbol": symbol.loc[genes].to_numpy()})
    for label, values in (("B", b), ("D", d), ("D_boot", ensemble)):
        score = out[label + "_months"] = np.abs(values).mean(0)
        out[label + "_rank"] = pd.Series(score).where(score > 1e-12).rank(ascending=False, method="min").astype("Int64")
    return out


def compare_b_d(features, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        ranks = pd.concat(pool.map(compare_organ, [(o, features[features.organ == o]) for o in ORGANS]), ignore_index=True)
    ranks.to_csv(OUT / "gene_contributions.csv.gz", index=False)
    rows = []
    for organ, g in ranks.groupby("organ"):
        for k in (10, 20, 50):
            bs = set(g.loc[g.B_rank.le(k), "gene_id"])
            for model in ("D", "D_boot"):
                ds = set(g.loc[g[model + "_rank"].le(k), "gene_id"])
                rows.append((organ, k, model, len(bs), len(ds), len(bs & ds), len(bs & ds) / len(bs | ds)))
    overlap = pd.DataFrame(rows, columns=["organ", "k", "comparison_to_B", "n_B", "n_D", "shared", "jaccard"])
    overlap.to_csv(OUT / "overlap.csv", index=False)
    overlap.query("k==20").to_csv(SOURCE / "Fig3_overlap.csv", index=False)
    ranks[ranks.organ.isin(["Kidney", "Muscle", "gWAT"])].to_csv(SOURCE / "Fig3_scatter.csv", index=False)


def read_pathways():
    lines = (RESOURCES / "reactome_v98/mouse.gmt").read_text(encoding="utf8").splitlines()
    return {t: (name, set(genes)) for t, name, *genes in (line.split("\t") for line in lines)}


def pathway_tests(features, cand):
    terms = read_pathways()
    ora = []
    for organ, g in features.groupby("organ"):
        background = set(g.gene_id.str.split(".").str[0])
        part = cand[cand.organ.eq(organ)]
        query = set(part.gene_id.str.split(".").str[0])
        symbols = dict(zip(part.gene_id.str.split(".").str[0], part.gene_symbol))
        if len(query) < 5:
            continue
        for term, (name, genes) in terms.items():
            size, hits = len(background & genes), sorted(query & genes)
            if 10 <= size <= 500:
                ora.append(dict(organ=organ, pathway=term, pathway_name=name, N=len(background), n=len(query), K=size, hits=len(hits), genes=";".join(symbols[x] for x in hits),
                                fold_enrichment=len(hits) * len(background) / (len(query) * size), p=hypergeom.sf(len(hits) - 1, len(background), size, len(query))))
    ora = pd.DataFrame(ora)
    ora["q"] = bh(ora.p)
    ora.sort_values(["q", "p"]).to_csv(SOURCE / "Supp_pathway_ORA.csv.gz", index=False)
    rows = []
    draws, rng = 50000, np.random.default_rng(1102)
    for organ, part in features.groupby("organ", sort=True):
        frame = part.groupby("gene_id").agg(importance=(METRIC, "sum"), n_types=("cell_type", "nunique"), symbol=("gene_symbol", "first")).reset_index()
        values = frame.importance.to_numpy().copy()
        values[values <= 1e-12] = 0.
        ranks = rankdata(values, method="average")
        strata = list(frame.groupby("n_types").indices.values())
        positions = {k.split(".")[0]: i for i, k in enumerate(frame.gene_id)}
        ii, jj, meta = [], [], []
        for term, (name, ids) in terms.items():
            hit = sorted(positions[x] for x in ids.intersection(positions))
            if 10 <= len(hit) <= 500:
                ii.extend([len(meta)] * len(hit))
                jj.extend(hit)
                top = sorted((i for i in hit if values[i] > 0), key=lambda i: -values[i])[:5]
                meta.append(dict(organ=organ, pathway=term, name=name, K=len(hit), N=len(frame), top_genes=";".join(frame.symbol.iloc[top])))
        matrix = csr_matrix((np.ones(len(jj)), (ii, jj)), shape=(len(meta), len(frame)))
        observed = matrix @ ranks
        expected = ranks.copy()
        for idx in strata:
            expected[idx] = ranks[idx].mean()
        null = matrix @ expected
        exceed = np.zeros(len(meta), int)
        for _ in range(0, draws, 100):
            perm = np.empty((len(ranks), 100))
            for idx in strata:
                perm[idx] = rng.permuted(np.broadcast_to(ranks[idx, None], (len(idx), 100)), axis=0)
            exceed += ((matrix @ perm) >= observed[:, None]).sum(axis=1)
        z = pd.DataFrame(meta)
        z["observed_mean_percentile"] = (observed / z.K - .5) / len(ranks)
        z["mean_percentile_excess"] = (observed - null) / z.K / len(ranks)
        z["p"] = (exceed + 1) / (draws + 1)
        rows.append(z)
    result = pd.concat(rows, ignore_index=True)
    result["q"] = bh(result.p)
    result.sort_values(["q", "p"]).to_csv(SOURCE / "Supp_pathway_rank_test.csv.gz", index=False)
    paths = pd.concat([pd.read_csv(ATTR / f"{o}/pathways.csv.gz") for o in ORGANS], ignore_index=True)
    short = paths.query("top_decile and member_top10_frequency>=0.8 and n_contributors>=2 and top1_share<=0.8").copy()
    short["n_organs"] = short.pathway.map(short.groupby("pathway").organ.nunique())
    short.sort_values(["n_organs", "member_top10_frequency", "score"], ascending=False).to_csv(SOURCE / "Fig6_recurrent_pathways.csv", index=False)


def export_tables():
    cohort = master()
    keep = set(folds().mouse_id)
    cohort[cohort.organ.isin(ORGANS) & cohort.mouse_id.isin(keep)].to_csv(SOURCE / "Fig1_cohort.csv", index=False)
    frames = pd.concat([pd.read_csv(ATTR / f"{o}/repeatability.csv") for o in ORGANS], ignore_index=True)
    frames.to_csv(SOURCE / "Fig4_fold_metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--single-cell", choices=["rerun", "frozen"], default="rerun", help="Use rerun stage 4 predictions or the frozen reference")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    model_statistics(args.single_cell)
    table, candidates = inventory()
    compare_b_d(table, args.workers)
    pathway_tests(table, candidates)
    export_tables()
    print("stage 5 complete", len(candidates), flush=True)
