# Multi-organ transcriptomic aging clocks

Analysis code for **Decoupling prediction and interpretation in multi-organ transcriptomic aging clocks reveals conserved cellular aging signatures in mice**.

Using approximately 11 million cells from ten paired organs of 32 PanSci mice, this study evaluates transcriptomic aging clocks with complementary roles. The Tissue-Guided (TG) clock predicts age from whole-tissue expression. The CellType+Comp (CTC) clock attributes age-related signals to cell types, gene expression and cellular composition.

## Repository contents

```text
clock/                 Clock algorithms, feature selection and cross-validation
pipeline/              Numbered analysis and validation scripts (stages 01–22)
singlecell/            Single-cell baseline models
config/                Model and analysis settings
README.md              Setup and reproduction instructions
requirements.lock.txt  Top-level Python dependencies
run_all.sh             Analysis launcher
LICENSE                MIT License
```

This repository contains source code and configuration. Study datasets and precomputed reference results are stored separately. They should not be committed to GitHub. The input manifest and helper script referenced in previous versions of this README are not included in this streamlined repository.

## Requirements

The analysis was developed with Linux, Python 3.12.8, 32 CPU cores recommended, and about 120 GB RAM for the largest organs. Stage 4 uses NVIDIA GPUs. The default launcher assigns three workers to each of GPU IDs 0–3.

Install the environment on Linux:

```bash
conda create -n immage python=3.12.8 pip
conda activate immage
python -m pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu126

export AGING_PYTHON="$(command -v python)"
export AGING_WORKDIR="$HOME/immage-work"
mkdir -p "$AGING_WORKDIR"
```

Use an absolute `AGING_WORKDIR` path outside this repository. It must have room for the input data (about 76.4 GB based on the local input manifest), intermediate files and results. In a new shell, reactivate the environment and set both environment variables again.

## Required inputs

All paths below are relative to `$AGING_WORKDIR`.

| Working-directory path | Expected input | Public source |
|---|---|---|
| `data/raw/pansci/` | Ten organ-specific PanSci H5AD files | [GEO GSE247719](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE247719) |
| `data/raw/tms/` | Tabula Muris Senis droplet and FACS H5AD files with official annotations | [Figshare v2](https://doi.org/10.6084/m9.figshare.8273102.v2) |
| `data/raw/human/OneK1K/` | `OneK1K.h5ad` | [CELLxGENE collection](https://cellxgene.cziscience.com/collections/dde06e0f-ab3b-46be-96a2-a8082383c4a1) |
| `data/raw/human/AIDA/` | `AIDA_Phase1_v2.h5ad` | [CELLxGENE collection](https://cellxgene.cziscience.com/collections/ced320a1-29f3-47c1-a735-513c7084d508) |
| `resources/aging_map/` | Aging Map mouse prior and study-specific annotation files | [Aging Map](https://sysomics.com/AgingMap/) |
| `resources/reactome_v98/` | Mouse Reactome v98 mapping and pathway files | [Reactome v98](https://download.reactome.org/98/Ensembl2Reactome.txt) |
| `resources/ensembl_human_step4/` | Human–mouse ortholog mapping | HGNC HCOP |

The public links identify the primary datasets. Additional annotation and derived resource files are required by the pipeline, and the public links alone may not provide these exact inputs. Obtain the full input set associated with the study before running the analysis. Check that the input filenames and resource files match those expected by `config/config.json` and `config/config_single_cell.json`.

**Reproducibility limitation:** this streamlined repository does not include a checksum manifest or input-verification script. It cannot verify that downloaded inputs match the study files byte for byte. The authors should provide the complete input set or its manifest with a stable download location for exact reproduction.

## Run the analysis

From the repository root, after preparing all inputs:

```bash
./run_all.sh
```

The launcher expects Bash and executes stages 01–22 in order. Set `AGING_WORKERS` to limit CPU parallelism for applicable stages. Its default is 10 workers.

### GPU configuration

The default stage 4 command uses GPU IDs 0–3 and three workers per GPU. Confirm that four GPUs are available before starting:

```bash
python -c "import torch; print(torch.cuda.device_count())"
```

For a single GPU, edit the stage 4 invocation in your local copy of `run_all.sh` to:

```bash
"$PY" 04_single_cell.py --gpus 0 --per-gpu 1
```

Keep the invocation inside its existing conditional. The launcher does not forward GPU options.

### Reusing single-cell predictions

To skip the GPU stage, use the launcher option:

```bash
./run_all.sh --frozen-single-cell
```

In this mode, provide the archived prediction CSV at:

```text
$AGING_WORKDIR/reference/outputs/20261118_seven_model_comparison/predictions.csv
```

The file must include the columns `organ`, `model`, `repeat`, `outer_fold`, `mouse_id`, `true_age` and `predicted_age`, with predictions for `pseudocell_en`, `flat_mil` and `hierarchical_mil` on the original mouse splits. Archived predictions are not included in this repository.

### Restarts and reference checks

The launcher skips stage 1 if `$AGING_WORKDIR/artifacts/cv/folds_mouse_level.csv` already exists. Stage 4 also reuses completed fold prediction files. For a clean run, use a fresh working directory after changing inputs, configuration or splits.

If `$AGING_WORKDIR/reference/outputs/` exists, the launcher automatically enables reference comparison scripts. Use this only with a complete, compatible reference archive. A partial archive can make comparison checks fail.

## Analysis stages

Numbered scripts are in [pipeline/](pipeline/). Parameters are in [config/config.json](config/config.json) and [config/config_single_cell.json](config/config_single_cell.json).

| Stage | Analysis |
|---|---|
| 01 | Perform quality control, aggregate counts by mouse and cell type, and fix mouse-level splits. |
| 02 | Fit elastic-net clocks with five repeats of four outer folds and three inner folds. |
| 03 | Fit 50-member CTC ensembles and rank gene–cell type pairs and pathways. |
| 04 | Train pseudocell elastic net and flat and hierarchical attention models. |
| 05 | Compare nine models, summarize candidates and test pathways. |
| 06–08 | Run 100 within-sex age permutations, estimate false discovery rates and test cross-organ sharing. |
| 09–11 | Test whether CTC-ranked genes support TG prediction using ablation, retuning and matched comparisons. |
| 12 | Assess candidate stability in disjoint halves of the mouse cohort. |
| 13–14 | Compare alternative regressors and extend the ridge and partial least squares tuning grids. |
| 15–17 | Test human blood associations in OneK1K and AIDA, including subset adjustment and exploratory low-detection analyses. |
| 18 | Validate the TG clock and CTC candidates in Tabula Muris Senis. |
| 19 | Compare CTC and TG using paired differences in mean absolute error. |
| 20 | Aggregate CTC contributions by cell type, including composition features. |
| 21 | Test age associations of plasma-cell proportions in TMS kidney, lung and gonadal adipose tissue. |
| 22 | Explore whether a candidate’s age slope differs between its selected organ and other organs in the same cell type. |

## Model names

| Manuscript name | Prediction file identifier | Original label |
|---|---|---|
| TA · Tissue-All | `pb_en` | A |
| TG · Tissue-Guided | `matched_pb_en` | B |
| CT · CellType | `celltype_en` | C |
| CTC · CellType+Comp | `joint_en` | D |
| TGC · Tissue-Guided+Comp | `matched_pb_composition_en` | E |
| Composition only | `composition_en` | — |
| Pseudocell elastic net | `pseudocell_en` | — |
| Flat attention multiple-instance learning | `flat_mil` | — |
| Hierarchical attention multiple-instance learning | `hierarchical_mil` | — |

## Use of a language model

Analysis code, figures and manuscript drafts were prepared with Claude (Anthropic) under the authors' direction. All reported numbers come from running the analysis code.

## License

The code is available under the [MIT License](LICENSE).