"""Stage 21: plasma-cell proportion with age in Tabula Muris Senis (Fig. 6b).

Kidney and lung droplet data carry an official "plasma cell" label. gWAT FACS data do not, so plasma cells there are
defined by Jchain (Igj) making up at least 0.5% of a cell's counts; the same rule is checked against labelled cells.
"""
from common import RESULTS, WORK
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr

OUT = RESULTS / "21_tms_plasma"
TMS = WORK / "data/raw/tms/tabula-muris-senis-{}-processed-official-annotations-{}.h5ad"
DATASETS = [("Kidney", "droplet", "Kidney"), ("Lung", "droplet", "Lung"), ("gWAT", "facs", "GAT")]
AGES = [3, 18, 21, 24]
SHARE = .005


def cells(platform, name):
    with h5py.File(str(TMS).format(platform, name), "r") as f:
        o = f["obs"][()]
        decode = lambda key: np.array([x.decode() for x in f["uns"][key + "_categories"][()]])[o[key]]
        var = np.array([x.decode() for x in f["raw.var"]["index"]])
        g = f["raw.X"]
        matrix = csr_matrix((g["data"][()], g["indices"][()], g["indptr"][()]), shape=(len(o), len(var)))
        meta = {"label": decode("cell_ontology_class"), "mouse": decode("mouse.id"), "sex": decode("sex"), "age": [int(a[:-1]) for a in decode("age")]}
    j, = np.flatnonzero(np.isin(var, ["Jchain", "Igj"]))
    library = np.asarray(matrix.sum(1)).ravel()
    return pd.DataFrame({**meta, "jchain_high": matrix[:, j].toarray().ravel() / library >= SHARE})


OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(1102)
mice, summary = [], []
for organ, platform, name in DATASETS:
    d = cells(platform, name)
    d["plasma_label"] = d.label == "plasma cell"
    labelled = d.plasma_label.any()
    d["plasma"] = d.plasma_label if labelled else d.jchain_high
    m = d.groupby(["mouse", "age", "sex"]).agg(n_cells=("label", "size"), plasma=("plasma", "mean")).reset_index()
    m.insert(0, "organ", organ)
    m["definition"] = "official label" if labelled else "Jchain-high cells"
    m = m[m.age.isin(AGES)]
    rho = spearmanr(m.age, m.plasma)[0]
    null = np.array([spearmanr(rng.permutation(m.age.to_numpy()), m.plasma)[0] for _ in range(10000)])
    summary.append(dict(organ=organ, platform=platform, definition=m.definition.iloc[0], mice=len(m), rho=rho, p_one_sided=(1 + (null >= rho).sum()) / 10001,
                        jchain_high_in_labelled_plasma=d[d.plasma_label].jchain_high.mean() if labelled else np.nan,
                        jchain_high_in_other_cells=d[~d.plasma_label & (d.label != "B cell")].jchain_high.mean(),
                        **{f"mean_{a}m": m[m.age == a].plasma.mean() for a in AGES}))
    mice.append(m)
pd.concat(mice).to_csv(OUT / "mouse_plasma_fraction.csv", index=False)
table = pd.DataFrame(summary)
table.to_csv(OUT / "summary.csv", index=False)
print(table.round(4).to_string(index=False))
