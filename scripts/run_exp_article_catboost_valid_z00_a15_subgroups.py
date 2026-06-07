import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent.parent.parent / "datasets"

import json
import numpy as np
import pandas as pd

from sklearn.metrics import balanced_accuracy_score, roc_auc_score, f1_score, precision_score, \
recall_score
from catboost import CatBoostClassifier, Pool

from utils import *

import warnings
warnings.filterwarnings('ignore')

params_sets = [
    {'norm_sample': True,
     'norm_patient': False,
     'method': 'logfit_4',
     'scale_pat': False},

     {'norm_sample': True,
     'norm_patient': False,
     'method': 'logfit_2',
     'scale_pat': False},

     {'norm_sample': True,
     'norm_patient': False,
     'method': 'mmmms_5',
     'scale_pat': False},

     {'norm_sample': True,
     'norm_patient': False,
     'method': 'mmmms_3',
     'scale_pat': False}
]

dataset = pd.read_csv(str(DATA_DIR / "dataset_30_01_26_weeks.csv"))

with open(str(DATA_DIR / "dataset_dict_30_01_26.json")) as infile:
    data_save_dict = json.load(infile)

n_samples = dataset.Patient_id.shape[0]
print(f'Dataset has {n_samples} patients')

metrics_list = ['auc', 'bal_acc', 'f1', 'precision', 'recall', 'specificity']
metrics_df = pd.DataFrame(columns=['Strategy', 'Method', 'Subgroup', 'Seed'] + metrics_list)

subgroups = {
    'All': {},
    'Males': {'Patient_gender': 'male'},
    'Females': {'Patient_gender': 'female'},
    'Age>55': {'Patient_age_min': 55},
    'Age<=55': {'Patient_age_max': 55},
}


def calculate_all_metrics(Y_true, predictions):
    if len(np.unique(Y_true)) < 2:
        return [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]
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


def apply_filter(mask, filt):
    if 'Patient_gender' in filt:
        mask = mask & (dataset['Patient_gender'] == filt['Patient_gender'])
    if 'Patient_age_min' in filt:
        mask = mask & (dataset['Patient_age'] > filt['Patient_age_min'])
    if 'Patient_age_max' in filt:
        mask = mask & (dataset['Patient_age'] <= filt['Patient_age_max'])
    return mask


def get_split_data_temporal(random_seed, filt):
    train_mask = (dataset['week'] >= 1) & (dataset['week'] <= 12) & dataset['Diagnosis'].isin(['Z00', 'A15'])
    test_mask = (dataset['week'] == 13) & dataset['Diagnosis'].isin(['Z00', 'A15'])

    train_mask = apply_filter(train_mask, filt)
    test_mask = apply_filter(test_mask, filt)

    train_patient_ids_all = dataset[train_mask]['Patient_id'].values
    test_patient_ids = dataset[test_mask]['Patient_id'].values

    np.random.seed(103 * random_seed)
    n_val = max(1, int(len(train_patient_ids_all) * 0.15))
    all_train_indices = np.arange(len(train_patient_ids_all))
    val_indices = np.random.choice(all_train_indices, size=n_val, replace=False)
    train_indices = np.delete(all_train_indices, val_indices)

    train_patient_ids = train_patient_ids_all[train_indices]
    val_patient_ids = train_patient_ids_all[val_indices]

    train_Y = dataset[dataset['Patient_id'].isin(train_patient_ids)]['D_bin_class'].values
    val_Y = dataset[dataset['Patient_id'].isin(val_patient_ids)]['D_bin_class'].values
    test_Y = dataset[dataset['Patient_id'].isin(test_patient_ids)]['D_bin_class'].values

    return train_patient_ids, val_patient_ids, test_patient_ids, train_Y, val_Y, test_Y


print("\n" + "="*60)
print("STRATEGY: temporal, filtered by subgroup")
print("  Both train AND test are filtered to subgroup")
print("="*60)

for subgroup_name, filt in subgroups.items():
    print(f"\n--- Subgroup: {subgroup_name} ---")
    test_preview = dataset[(dataset['week'] == 13) & dataset['Diagnosis'].isin(['Z00', 'A15'])]
    test_preview = apply_filter(pd.Series([True] * len(test_preview), index=test_preview.index), filt)
    n_test = test_preview.sum()
    n_a15 = ((test_preview) & (dataset.loc[test_preview.index, 'Diagnosis'] == 'A15')).sum()
    print(f"  Test size: {n_test} (A15: {n_a15})")

    for pset in params_sets:
        norm_sample = pset['norm_sample']
        method = pset['method']
        scale_pat = pset['scale_pat']
        print(f"\n  Method: {method}")

        for random_seed in range(16):
            train_patient_ids, val_patient_ids, test_patient_ids, train_Y, val_Y, test_Y = get_split_data_temporal(random_seed, filt)

            if len(train_patient_ids) < 5 or len(test_patient_ids) < 3:
                print(f"    Seed {random_seed}: skipped (too few samples)")
                metrics_df.loc[len(metrics_df.index)] = ['temporal', method, subgroup_name, random_seed] + [np.nan] * 6
                continue

            if len(np.unique(test_Y)) < 2:
                print(f"    Seed {random_seed}: skipped (single class in test)")
                metrics_df.loc[len(metrics_df.index)] = ['temporal', method, subgroup_name, random_seed] + [np.nan] * 6
                continue

            X_train_split = get_data(data_save_dict, np.tile(train_patient_ids, 1), filter=True, norm_sample=norm_sample, features=FEATURES, delimeter=1.0)
            X_val_split = get_data(data_save_dict, np.tile(val_patient_ids, 1), filter=True, norm_sample=norm_sample, features=FEATURES, delimeter=1.0)
            X_test_split = get_data(data_save_dict, np.tile(test_patient_ids, 1), filter=True, norm_sample=norm_sample, features=FEATURES, delimeter=1.0)

            if scale_pat:
                X_train_split = scale_patient(X_train_split)
                X_val_split = scale_patient(X_val_split)
                X_test_split = scale_patient(X_test_split)

            X_train_split, Y_train_split, _ = featurize_data(X_train_split, np.tile(train_patient_ids, 1), list(train_Y), method=method)
            X_val_split, Y_val_split, _ = featurize_data(X_val_split, np.tile(val_patient_ids, 1), list(val_Y), method=method)
            X_test_split, Y_test_split, _ = featurize_data(X_test_split, np.tile(test_patient_ids, 1), list(test_Y), method=method)

            if len(np.unique(Y_val_split)) < 2:
                Y_val_split = Y_train_split[:1]
                X_val_split = X_train_split[:1]

            model = CatBoostClassifier(iterations=1500, learning_rate=0.05, loss_function='Logloss',
                                thread_count=8, max_depth=10, l2_leaf_reg=8, early_stopping_rounds=5)

            train_pool = Pool(X_train_split, Y_train_split)
            eval_pool = Pool(X_val_split, Y_val_split)
            model.fit(train_pool, eval_set=eval_pool, verbose=False)
            predictions = model.predict_proba(X_test_split)[:, 1]

            metrics_values = calculate_all_metrics(Y_test_split, predictions)
            metrics_df.loc[len(metrics_df.index)] = ['temporal', method, subgroup_name, random_seed] + metrics_values

        valid = metrics_df[(metrics_df['Method'] == method) & (metrics_df['Subgroup'] == subgroup_name)].dropna()
        if len(valid) > 0:
            print(f"    Seed 0: AUC={valid.iloc[0]['auc']:.4f}, mean AUC={valid['auc'].mean():.4f}")

print("\nExperiment completed")

summary_df = metrics_df.dropna(subset=['auc']).groupby(['Strategy', 'Subgroup', 'Method'])[metrics_list].agg(['mean', 'std']).reset_index()
summary_df.columns = ['Strategy', 'Subgroup', 'Method'] + [f'{m}_{s}' for m in metrics_list for s in ['mean', 'std']]
summary_df.to_csv('exp_binary_article_catboost_temporal_subgroups_summary.csv', index=False)

metrics_df.to_csv('exp_binary_article_catboost_temporal_subgroups.csv', index=False)
print("Results saved to exp_binary_article_catboost_temporal_subgroups.csv")
