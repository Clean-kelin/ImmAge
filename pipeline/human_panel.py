"""Mouse immune candidates with one-to-one human orthologs and mouse age slopes."""
from common import ARTIFACTS, RESOURCES, RESULTS, folds
from common import master as load_master
import numpy as np
import pandas as pd
import statsmodels.api as sm

LINEAGE = {"Lymphoid cells_T cells": "T", "Lymphoid cells_B cells": "B", "Myeloid cells": "Mono"}


def candidate_panel():
    c = pd.read_csv(RESULTS / "05_interpret/expression_candidates.csv")
    c = c[c.cell_type.isin(LINEAGE)].copy()
    c["lineage"] = c.cell_type.map(LINEAGE)
    h = pd.read_csv(RESOURCES / "ensembl_human_step4/human_mouse_hcop.txt.gz", sep="\t", dtype=str)
    e = h[h.support.str.contains(r"(?:^|,)Ensembl(?:,|$)", regex=True)]
    human = []
    for gene in c.gene_id:
        source = gene.split(".")[0]
        ids = e[e.mouse_ensembl_gene == source].human_ensembl_gene.unique()
        reverse = e[e.human_ensembl_gene.isin(ids)].mouse_ensembl_gene.unique()
        human.append(ids[0] if len(ids) == 1 and ids[0].startswith("ENSG") and set(reverse) == {source} else "")
    c["human_id"] = human
    table = load_master()
    cohort = set(folds().mouse_id)
    slopes = []
    for row in c.itertuples():
        with np.load(ARTIFACTS / f"pseudobulk/{row.organ}.npz") as z:
            which = (z["cell_type"] == row.cell_type) & np.isin(z["mouse_id"], list(cohort)) & (z["n_cells"] >= 20)
            j, = np.flatnonzero(z["gene_id"] == row.gene_id)
            frame = pd.DataFrame(dict(mouse_id=z["mouse_id"][which], value=np.log1p(1e6 * z["counts"][which, j] / z["library_size"][which])))
        frame = frame.merge(table[table.organ == row.organ], on="mouse_id")
        X = np.column_stack([np.ones(len(frame)), frame.age_months, frame.sex.eq("M")]).astype(float)
        slopes.append(sm.OLS(frame.value.to_numpy(), X).fit().params[1])
    c["mouse_slope"] = slopes
    return c
