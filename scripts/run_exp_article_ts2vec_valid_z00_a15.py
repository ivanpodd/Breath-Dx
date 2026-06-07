import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent.parent.parent / "datasets"

import sys, os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent.parent.parent / "datasets"
TS2VEC_DIR = REPO_ROOT.parent / "ts2vec"
sys.path.insert(0, str(TS2VEC_DIR))

from ts2vec import TS2Vec
import datautils
import tasks

import importlib.util
spec = importlib.util.spec_from_file_location("utils_no_typing", str(REPO_ROOT / "utils" / "utils_no_typing.py"))
utils_no_typing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(utils_no_typing)

FEATURES = utils_no_typing.FEATURES
START = utils_no_typing.START
END = utils_no_typing.END
SAMPLE_RATE = utils_no_typing.SAMPLE_RATE
get_data = utils_no_typing.get_data
scale_patient = utils_no_typing.scale_patient
featurize_data = utils_no_typing.featurize_data

import json
import numpy as np
import pandas as pd
import torch
import random

import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score, precision_score, recall_score


def seed_everything(seed, workers: bool = False) -> int:
    os.environ["PL_GLOBAL_SEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calculate_all_metrics(Y_true, predictions):
    auc = roc_auc_score(Y_true, predictions)
    pred_binary = (predictions > 0.5).astype(int)
    bal_acc = balanced_accuracy_score(Y_true, pred_binary)
    f1 = f1_score(Y_true, pred_binary, zero_division=0)
    precision = precision_score(Y_true, pred_binary, zero_division=0)
    recall = recall_score(Y_true, pred_binary, zero_division=0)
    tn = np.sum((Y_true == 0) & (pred_binary == 0))
    fp = np.sum((Y_true == 0) & (pred_binary == 1))
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    return [auc, bal_acc, f1, precision, recall, specificity]


DATASET_CSV = str(DATA_DIR / "dataset_30_01_26_weeks.csv")
DATASET_JSON = str(DATA_DIR / "dataset_dict_30_01_26.json")

dataset = pd.read_csv(DATASET_CSV)
n_samples = dataset.Patient_id.shape[0]
print(f'Dataset has {n_samples} patients')

with open(DATASET_JSON) as infile:
    data_save_dict = json.load(infile)

norm_sample = True
scale_pat = False

n_splits = 5

seed_everything(369)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")

train_mask = (dataset['week'] >= 1) & (dataset['week'] <= 12) & dataset['Diagnosis'].isin(['Z00', 'A15'])
test_mask = (dataset['week'] == 13) & dataset['Diagnosis'].isin(['Z00', 'A15'])

train_val_ind_all = np.array(dataset[train_mask]['Patient_id'])
test_ind = np.array(dataset[test_mask]['Patient_id'])

Y_test_raw = dataset[dataset['Patient_id'].isin(test_ind)]['D_bin_class'].values
targets_test = list(Y_test_raw)

X_test_split = get_data(data_save_dict, np.tile(test_ind, 1), filter=True, norm_sample=norm_sample, features=FEATURES, delimeter=1.0)
X_test_split = X_test_split.transpose(0, 2, 1)
if scale_pat:
    X_test_split = scale_patient(X_test_split)

print(f"Train pool: {len(train_val_ind_all)}, Test: {len(test_ind)}")
print(f"Test Z00={np.sum(np.array(targets_test)==0)}, A15={np.sum(np.array(targets_test)==1)}")

metrics_list = ['auc', 'bal_acc', 'f1', 'precision', 'recall', 'specificity']
metrics_df_rows = []

for random_seed in range(n_splits):
    np.random.seed(103 * random_seed)

    n_val = int(len(train_val_ind_all) * 0.15)
    indices = np.random.choice(len(train_val_ind_all), size=n_val, replace=False)
    val_ind = train_val_ind_all[indices]
    train_ind = np.delete(train_val_ind_all, indices, axis=0)

    train_Y = dataset[dataset['Patient_id'].isin(list(train_ind))]['D_bin_class'].values
    val_Y = dataset[dataset['Patient_id'].isin(list(val_ind))]['D_bin_class'].values
    targets_train = list(train_Y)
    targets_val = list(val_Y)

    X_train_split = get_data(data_save_dict, np.tile(train_ind, 1), filter=True, norm_sample=norm_sample, features=FEATURES, delimeter=1.0)
    X_val_split = get_data(data_save_dict, np.tile(val_ind, 1), filter=True, norm_sample=norm_sample, features=FEATURES, delimeter=1.0)

    if scale_pat:
        X_train_split, X_val_split = scale_patient(X_train_split), scale_patient(X_val_split)

    X_train_split = X_train_split.transpose(0, 2, 1)
    Y_train, Y_test = np.array(targets_train), np.array(targets_test)

    print(X_train_split.shape, Y_train.shape, X_test_split.shape, Y_test.shape)

    seed_everything(369)

    model = TS2Vec(
        input_dims=8,
        device=device,
        output_dims=320,
        batch_size=64,
        lr=0.001
    )

    loss_log = model.fit(
        X_train_split,
        n_epochs=40,
        verbose=False,
    )

    out, eval_res = tasks.eval_classification(model, X_train_split, Y_train, X_test_split, Y_test, eval_protocol='linear')
    print(eval_res)

    y_score = np.asarray(out).squeeze()
    if y_score.ndim > 1 and y_score.shape[1] == 2:
        y_score = y_score[:, 1]

    metrics_values = calculate_all_metrics(Y_test, y_score)
    metrics_df_rows.append(['temporal', random_seed] + metrics_values)
    print(f"Seed {random_seed}: AUC={metrics_values[0]:.4f}, Bal Acc={metrics_values[1]:.4f}")

metrics_df = pd.DataFrame(metrics_df_rows, columns=['Strategy', 'Seed'] + metrics_list)
summary_df = metrics_df.groupby(['Strategy'])[metrics_list].agg(['mean', 'std']).reset_index()
summary_df.columns = ['Strategy'] + [f'{m}_{s}' for m in metrics_list for s in ['mean', 'std']]

metrics_df.to_csv('exp_binary_article_ts2vec_temporal.csv', index=False)
summary_df.to_csv('exp_binary_article_ts2vec_temporal_summary.csv', index=False)
print(f"\nFinal: AUC={summary_df['auc_mean'].iloc[0]:.3f} +/- {summary_df['auc_std'].iloc[0]:.3f}")
print("Results saved to exp_binary_article_ts2vec_temporal.csv")
