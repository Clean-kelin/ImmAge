"""Stage 1: QC, raw-count pseudobulk aggregation and frozen mouse-level splits."""
from common import ARTIFACTS, config

from clock.cv import build_splits
from clock.data import prepare


if __name__ == "__main__":
    run = ARTIFACTS / "run_records/prepare"
    run.mkdir(parents=True, exist_ok=True)
    cfg = config()
    prepare(cfg, run, aggregate=True)
    build_splits(cfg, run)
