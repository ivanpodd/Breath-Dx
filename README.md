# breath-dx

Repository for breath-based diagnosis experiments.

## Prerequisites

This project requires the following tools and data:
- Conda (Miniconda or Anaconda)
- Git
- The S-OH dataset, cloned/copied next to this repository

The expected directory layout is:

```
workdir/                       # Any parent directory
├── breath-dx/                 # This repository
├── S-OH/                      # S-OH dataset (see Data below)
└── ts2vec/                    # Cloned TS2Vec repository (see TS2Vec Setup below)
```

## Data

The scripts read from the **S-OH** dataset, which must live in the same folder as
`breath-dx/` (i.e. a sibling directory `../S-OH`). The location can be overridden
with the `SOH_DIR` environment variable.

Get the dataset by cloning the `ivanpodd/S-OH` repository from HuggingFace:

```bash
git clone https://huggingface.co/datasets/ivanpodd/S-OH
```

Two data sources are supported:

| `SOH_SOURCE` | Source |
|--------------|--------|
| `combined` (default) | `S-OH/S-OH_data_dict.json` (single dict of all patients) |
| `individual` | `S-OH/data/<ICD>/patient_<id>.json` (per-patient files) |

Metadata is read from `S-OH/metadata.csv`.

Set these when running, for example:

```bash
# per-patient JSONs instead of the combined dict
SOH_SOURCE=individual python run_exp_article_catboost_valid_z00_a15.py

# custom S-OH location
SOH_DIR=/path/to/S-OH python run_exp_article_catboost_valid_z00_a15.py
```

Script families:
- `run_exp_article_*_z00_a15*.py` use the full S-OH metadata (all classes, weeks 1–13).
- `run_exp_article_*_valid.py` (without `z00_a15`) and `lstm_baseline.py` use the original
  8-class subset (`Week <= 11` and `D_class <= 7`, 1027 patients) to reproduce the paper experiments.
- `run_exp_article_cnn_valid.py` / `run_exp_article_resnet_valid.py` use the combined dict
  restricted to that same 8-class subset.

## Environment Setup

Three conda environments are needed, one per dependency group. Create them from the YAML files in `envs/`:

```bash
# For most scripts (CatBoost, RF, HGB, XGBoost, LSTM, CNN, ResNet, InceptionTime)
conda env create -f envs/env-enose.yml

# For Graphormer (HuggingFace transformers)
conda env create -f envs/env-graphormer.yml

# For TS2Vec (older Python/numpy/torch versions)
conda env create -f envs/env-enose-ts2vec.yml
```

## TS2Vec Setup

TS2Vec is a separate upstream repository. Clone it as a sibling of `breath-dx/`:

```bash
cd workdir/             # Same parent directory as breath-dx/
git clone https://github.com/zhihanyue/ts2vec.git
```

Then copy the modified files from `breath-dx/ts2vec_modified_files/` into the cloned `ts2vec/` directory:

```bash
cp breath-dx/ts2vec_modified_files/__init__.py ts2vec/__init__.py
cp -r breath-dx/ts2vec_modified_files/tasks/* ts2vec/tasks/
```

## Running the Scripts

All scripts can be run from inside the `scripts/` directory. Activate the appropriate environment first:

```bash
cd breath-dx/scripts

# For most scripts:
conda activate enose

# For Graphormer:
conda activate graphormer

# For TS2Vec:
conda activate enose-ts2vec
```

Then run any script:

```bash
python run_exp_article_catboost_valid_z00_a15.py
```

### Available Scripts

| Script | Model | Environment |
|--------|-------|-------------|
| `run_exp_article_catboost_valid.py` | CatBoost (binary) | enose |
| `run_exp_article_catboost_valid_z00_a15.py` | CatBoost (binary Z00/A15) | enose |
| `run_exp_article_catboost_valid_z00_a15_subgroups.py` | CatBoost (binary, by gender/age) | enose |
| `run_exp_article_catboost_demographic_z00_a15.py` | CatBoost (demographic features only) | enose |
| `run_exp_article_rf_valid.py` | Random Forest (binary) | enose |
| `run_exp_article_rf_valid_z00_a15.py` | Random Forest (binary) | enose |
| `run_exp_article_hgb_valid.py` | HistGradientBoosting (binary) | enose |
| `run_exp_article_hgb_valid_z00_a15.py` | HistGradientBoosting (binary) | enose |
| `run_exp_article_xgboost_valid.py` | XGBoost (binary) | enose |
| `run_exp_article_xgboost_valid_z00_a15.py` | XGBoost (binary) | enose |
| `lstm_baseline.py` | LSTM (binary) | enose |
| `run_exp_article_lstm_valid_z00_a15.py` | LSTM (binary) | enose |
| `run_exp_article_incTime_valid.py` | InceptionTime (binary) | enose |
| `run_exp_article_incTime_valid_z00_a15.py` | InceptionTime (binary) | enose |
| `run_exp_article_cnn_valid.py` | CNN/HeightWiseCNN (binary) | enose |
| `run_exp_article_cnn_valid_z00_a15.py` | CNN (binary) | enose |
| `run_exp_article_resnet_valid.py` | ResNet (binary) | enose |
| `run_exp_article_resnet_valid_z00_a15.py` | ResNet (binary) | enose |
| `run_exp_article_graphormer_valid.py` | Graphormer (binary) | graphormer |
| `run_exp_article_graphormer_valid_z00_a15.py` | Graphormer (binary) | graphormer |
| `run_exp_article_ts2vec_valid.py` | TS2Vec (binary) | enose-ts2vec |
| `run_exp_article_ts2vec_valid_z00_a15.py` | TS2Vec (binary) | enose-ts2vec |

### Output

Each script writes CSV files to the current working directory:
- `exp_binary_article_<model>_temporal.csv` - Per-seed metrics
- `exp_binary_article_<model>_temporal_summary.csv` - Mean/std across seeds

GPU is recommended for deep learning scripts (LSTM, CNN, ResNet, InceptionTime, Graphormer, TS2Vec).
