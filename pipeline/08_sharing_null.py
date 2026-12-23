"""Cross-organ sharing against constrained randomization and the age-permutation runs."""
from pathlib import Path

from common import ORGANS, RESULTS
import numpy as np
import pandas as pd

SOURCE = RESULTS / "02_candidate_pipeline_v2"
OUT = RESULTS / "03_sharing_null"
DRAWS = 10000
SEED = 20261122


def read_perm(folder):
    return pd.concat([pd.read_csv(folder / f"{o}.csv.gz") for o in ORGANS], ignore_index=True)


def sharing(frame):
    multi = frame.groupby("gene_id").organ.nunique()
    same = frame.groupby(["cell_type", "gene_id"]).organ.nunique().reset_index()
    return int((multi >= 2).sum()), int(same.loc[same.organ >= 2, "gene_id"].nunique())


def p_value(null, observed):
    return (1 + int((np.asarray(null) >= observed).sum())) / (len(null) + 1)


true = read_perm(SOURCE / "perm_0000")
candidates = true[true.strict | true.expanded]
observed = sharing(candidates)
eligible = true[true.panel_frequency >= .8]
genes = pd.Index(sorted(eligible.gene_id.unique()))
types = pd.Index(sorted(eligible.cell_type.unique()))
strata = []
for (organ, cell_type), group in candidates.groupby(["organ", "cell_type"]):
    pool = eligible[(eligible.organ == organ) & (eligible.cell_type == cell_type)]
    strata.append((ORGANS.index(organ), types.get_loc(cell_type), genes.get_indexer(pool.gene_id), len(group)))
rng = np.random.default_rng(SEED)
null = np.zeros((DRAWS, 2), dtype=int)
for i in range(DRAWS):
    organ, kind, gene = [], [], []
    for o, t, pool, n in strata:
        gene.append(rng.choice(pool, n, replace=False))
        organ.append(np.full(n, o))
        kind.append(np.full(n, t))
    organ, kind, gene = map(np.concatenate, (organ, kind, gene))
    by_gene = np.unique(np.column_stack([gene, organ]), axis=0)
    null[i, 0] = int((np.bincount(by_gene[:, 0]) >= 2).sum())
    by_pair = np.unique(np.column_stack([kind, gene, organ]), axis=0)
    _, inverse, counts = np.unique(by_pair[:, :2], axis=0, return_inverse=True, return_counts=True)
    null[i, 1] = len(np.unique(by_pair[counts[inverse.ravel()] >= 2, 1]))
OUT.mkdir(exist_ok=True)
pd.DataFrame(null, columns=["multi_organ_genes", "same_type_genes"]).to_csv(OUT / "randomization_null.csv.gz", index=False)
rows = []
for j, name in enumerate(["multi_organ_genes", "same_type_genes"]):
    rows.append(dict(statistic=name, observed=observed[j], null_mean=null[:, j].mean(), null_p025=np.quantile(null[:, j], .025),
                     null_p975=np.quantile(null[:, j], .975), enrichment=observed[j] / null[:, j].mean() if null[:, j].mean() else np.nan,
                     p=p_value(null[:, j], observed[j])))
summary = pd.DataFrame(rows)
summary.to_csv(OUT / "randomization_summary.csv", index=False)
print(summary.to_string(index=False))
