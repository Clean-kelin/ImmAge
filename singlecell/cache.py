"""Training-aware cell cache and tensor helpers for the single-cell baselines."""
import os

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
import torch

from clock.data import column, load_organ, strings
from clock.features import FeatureBuilder
from clock.provenance import ROOT, write_json


def prepare(config, run, fit, valid, excluded, ages, organ):
    """Select the panel on fitting mice and cache log-normalized cells for fit and evaluation mice."""
    data = load_organ(organ, sorted(fit + valid))
    tr = np.array([data.mouse_position[m] for m in fit])
    selector_y = np.full(len(data.mice), np.nan)
    selector_y[tr] = [ages[m] for m in fit]
    builder = FeatureBuilder(config["features"], "celltype_en").fit(data, tr, selector_y)
    panel = builder.feature_table()
    panel.to_csv(run / "inner_training_panel.csv", index=False)
    genes = sorted(set(panel.gene_id))
    types = sorted(set(data.types[np.isin(data.row_mice, fit)]))
    write_json(run / "gene_order.json", genes)
    write_json(run / "cell_type_order.json", types)
    rawpath, = list((ROOT / "data/raw/pansci").glob(f"GSE247719_PanSci_*_{organ}_adata.h5ad"))
    cache = run / "cell_cache"
    cache.mkdir()
    chunks = {m: [] for m in fit + valid}
    labels = {m: [] for m in fit + valid}
    with h5py.File(rawpath, "r") as handle:
        raw = handle["layers/raw_counts"]
        rawgenes = strings(column(handle["var"], "gene_id"))
        positions = {g: i for i, g in enumerate(rawgenes)}
        columns = np.array([positions[g] for g in genes])
        ids = column(handle["obs"], "ID")
        ct = column(handle["obs"], "Main_cell_type")
        mids = np.array([str(int(x)) for x in ids])
        ct = np.array([str(x).strip() for x in ct])
        allowed = np.zeros(len(ids), bool)
        allowed[np.load(ROOT / f"artifacts/qc/{organ}_kept_rows.npy")] = True
        allowed &= np.isin(mids, fit + valid) & np.isin(ct, types)
        assert not np.isin(mids[allowed], excluded).any()
        ctmap = {c: i for i, c in enumerate(types)}
        for start in range(0, len(ids), 20000):
            stop = min(start + 20000, len(ids))
            local = np.flatnonzero(allowed[start:stop])
            if not len(local):
                continue
            ptr = raw["indptr"][start:stop + 1]
            lo, hi = int(ptr[0]), int(ptr[-1])
            block = sparse.csr_matrix((raw["data"][lo:hi], raw["indices"][lo:hi], ptr - lo), shape=(stop - start, len(rawgenes)))[local]
            library = np.asarray(block.sum(1)).ravel()
            assert (library > 0).all()
            projected = block[:, columns].astype("float32").multiply((1e6 / library)[:, None]).tocsr()
            projected.data = np.log1p(projected.data)
            selected = local + start
            for m in np.unique(mids[selected]):
                mask = mids[selected] == m
                chunks[m].append(projected[mask])
                labels[m].append(np.array([ctmap[x] for x in ct[selected[mask]]], dtype="int16"))
    for m in fit + valid:
        sparse.save_npz(cache / f"{m}.npz", sparse.vstack(chunks.pop(m), format="csr"))
        np.savez_compressed(cache / f"{m}_rows.npz", types=np.concatenate(labels.pop(m)))


def load_cache(run, fit, valid):
    bags = {}
    for m in fit + valid:
        with np.load(run / "cell_cache" / f"{m}_rows.npz") as d:
            types = d["types"]
        bags[m] = (sparse.load_npz(run / "cell_cache" / f"{m}.npz"), types)
    return bags


def cell_scaler(bags, fit):
    mean = np.mean([np.asarray(bags[m][0].mean(0)).ravel() for m in fit], axis=0, dtype=np.float64)
    second = np.mean([np.asarray(bags[m][0].power(2).mean(0)).ravel() for m in fit], axis=0, dtype=np.float64)
    scale = np.sqrt(np.maximum(second - mean ** 2, 0))
    scale[scale < 1e-6] = 1
    return mean.astype("float32"), scale.astype("float32")


def tensor_bag(bags, m, indices, mean, scale, device):
    x, t = bags[m]
    values = (x[indices].toarray() - mean) / scale
    assert np.isfinite(values).all()
    return torch.from_numpy(values).to(device), torch.from_numpy(t[indices].astype("int64")).to(device)


def evaluate(model, bags, mice, draws, mean, scale, device, ym, ys):
    model.eval()
    pred = []
    with torch.no_grad():
        for m in mice:
            values = [float(model(*tensor_bag(bags, m, idx, mean, scale, device)).cpu()) * ys + ym for idx in draws[m]]
            pred.append(float(np.mean(values)))
    return np.array(pred)
