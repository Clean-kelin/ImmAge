"""Stage 4: pseudocell and attention-MIL baselines with the original nested protocol."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
import shutil
import tempfile
import traceback
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "2"
from common import CODE, ORGANS, RESULTS, ages, folds
import numpy as np
import pandas as pd

OUT = RESULTS / "04_single_cell"
MODELS = {"pseudocell_en": "pseudo", "flat_mil": "flat", "hierarchical_mil": "hierarchical"}


def single_cell_config():
    from common import RAW
    config = json.loads((CODE / "config/config_single_cell.json").read_text(encoding="utf8"))
    config["_input_dir"] = str(RAW / "pansci")
    return config


def stage(base, config, organ, fit, evaluation, outer_test, age, candidates, inner, epochs=None):
    from singlecell.cache import load_cache, prepare
    from singlecell.cell_cv import MIL, fit_mil, fit_pseudo
    import torch
    base.mkdir(parents=True)
    training = {m: age[m] for m in fit}
    prepare(config, base, fit, evaluation, outer_test if inner else [], training, organ)
    bags = load_cache(base, fit, evaluation)
    genes = json.loads((base / "gene_order.json").read_text(encoding="utf8"))
    types = json.loads((base / "cell_type_order.json").read_text(encoding="utf8"))
    panel = pd.read_csv(base / "inner_training_panel.csv")
    fit_pseudo(base, bags, fit, evaluation, training, panel, genes, types, candidates, config["en"])
    for arch in ("flat", "hierarchical"):
        fit_mil(base, bags, fit, evaluation, training, genes, types, arch, MIL["max_epochs"] if inner else epochs[arch],
                {m: age[m] for m in evaluation} if inner else None)
    del bags
    torch.cuda.empty_cache()


def fold_job(task):
    organ, repeat, outer = task
    target = OUT / organ / f"r{repeat}_f{outer}.csv"
    if target.exists():
        return organ, repeat, outer, "reused"
    from singlecell.cell_cv import MIL, choose_pseudo
    config = single_cell_config()
    age = {m: float(v) for m, v in ages().items()}
    fold = folds().query("repeat==@repeat and outer_fold==@outer")
    train = fold[fold.role == "train"]
    fit = train.mouse_id.tolist()
    test = fold[fold.role == "test"].mouse_id.tolist()
    candidates = [(float(a), float(r)) for a in config["en"]["alphas"] for r in config["en"]["l1_ratios"]]
    root = tempfile.mkdtemp(prefix=f"{organ}_r{repeat}_f{outer}_", dir=OUT / "tmp")
    try:
        predictions, logs, best = [], [], {"flat": [], "hierarchical": []}
        for index in sorted(train.inner_fold.unique()):
            fitting = train[train.inner_fold != index].mouse_id.tolist()
            valid = train[train.inner_fold == index].mouse_id.tolist()
            path = Path(root) / f"inner_{index}"
            stage(path, config, organ, fitting, valid, test, age, candidates, True)
            predictions.append(pd.read_csv(path / "pseudo_predictions.csv", dtype={"mouse_id": str}))
            logs.append(pd.read_csv(path / "pseudo_fit_log.csv"))
            for arch in best:
                best[arch].append(json.loads((path / f"{arch}_summary.json").read_text(encoding="utf8"))["epochs"])
            shutil.rmtree(path)
        selected, _ = choose_pseudo(pd.concat(predictions), pd.concat(logs), {m: age[m] for m in fit})
        epochs = {arch: int(np.median(values)) for arch, values in best.items()}
        final = Path(root) / "outer"
        stage(final, config, organ, fit, test, test, age, [selected], False, epochs)
        parts = []
        for model, name in MODELS.items():
            frame = pd.read_csv(final / f"{name}_predictions.csv", dtype={"mouse_id": str})
            frame["true_age"] = frame.mouse_id.map(age)
            parts.append(frame.assign(organ=organ, model=model, repeat=repeat, outer_fold=outer, seed=MIL["seed"]))
        out = pd.concat(parts)[["organ", "model", "repeat", "outer_fold", "seed", "mouse_id", "true_age", "predicted_age"]]
        target.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(target.with_suffix(".tmp"), index=False)
        target.with_suffix(".tmp").replace(target)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return organ, repeat, outer, "done"


def assign_gpu(queue):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(queue.get())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--organs", nargs="+", default=ORGANS)
    parser.add_argument("--repeats", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--per-gpu", type=int, default=3)
    args = parser.parse_args()
    (OUT / "tmp").mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    queue = ctx.Manager().Queue()
    slots = [g for g in args.gpus for _ in range(args.per_gpu)]
    for gpu in slots:
        queue.put(gpu)
    tasks = [(o, r, f) for o in args.organs for r in args.repeats for f in args.folds]
    failed = 0
    with ProcessPoolExecutor(max_workers=len(slots), mp_context=ctx, initializer=assign_gpu, initargs=(queue,)) as pool:
        jobs = {pool.submit(fold_job, t): t for t in tasks}
        for job in as_completed(jobs):
            try:
                print(*job.result(), flush=True)
            except Exception:
                failed += 1
                print("FAILED", jobs[job], traceback.format_exc(), flush=True)
    raise SystemExit(1 if failed else 0)
