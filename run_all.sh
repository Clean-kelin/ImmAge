#!/usr/bin/env bash
# Reproduce the analysis. Usage: AGING_WORKDIR=/path/to/work ./run_all.sh [--frozen-single-cell]
set -euo pipefail
: "${AGING_WORKDIR:?Set AGING_WORKDIR}"
PY="${AGING_PYTHON:-python}"
cd "$(dirname "$0")/pipeline"
export PYTHONDONTWRITEBYTECODE=1
WORKERS="${AGING_WORKERS:-10}"
GATE=true; [ -d "$AGING_WORKDIR/reference/outputs" ] || GATE=false
MODE=rerun; [ "${1:-}" = "--frozen-single-cell" ] && MODE=frozen
gate() { if $GATE; then "$PY" "$@"; fi; }
if [ ! -f "$AGING_WORKDIR/artifacts/cv/folds_mouse_level.csv" ]; then "$PY" 01_prepare.py; gate gate_01_prepare.py; fi
"$PY" 02_fit_models.py --workers "$WORKERS"; gate gate_02_models.py
"$PY" 03_attribution.py --workers "$WORKERS"; gate gate_03_attribution.py
if [ "$MODE" = rerun ]; then "$PY" 04_single_cell.py; fi
"$PY" 05_interpret.py --single-cell "$MODE"
if [ "$MODE" = frozen ]; then gate gate_05_interpret.py --frozen-single-cell; else gate gate_05_interpret.py; fi
"$PY" 06_permutation.py --first 0 --last 100 --workers "$WORKERS"
"$PY" 07_permutation_summary.py
"$PY" 08_sharing_null.py
"$PY" 09_bridge.py --workers "$WORKERS"
"$PY" 10_bridge_retuned.py --workers "$WORKERS"
"$PY" 11_bridge_summary.py
"$PY" 12_independent_halves.py --workers "$WORKERS"
"$PY" 13_regressors.py --workers "$WORKERS"
"$PY" 14_regressors_extended.py
"$PY" 15_human_t_subsets.py
"$PY" 16_human_expanded.py
"$PY" 17_human_low_detection.py
"$PY" 18_tms.py
"$PY" 19_ctc_vs_tg.py
"$PY" 20_celltype_contributions.py --workers "$WORKERS"
"$PY" 21_tms_plasma.py
"$PY" 22_organ_specificity.py
gate gate_06_experiments.py
