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

dataset = pd.read_csv(str(DATA_DIR / "dataset_30_01_26_weeks.csv"))

with open(str(DATA_DIR / "dataset_dict_30_01_26.json")) as infile:
    data_save_dict = json.load(infile)

n_samples = dataset.Patient_id.shape[0]
print(f'Dataset has {n_samples} patients')

metrics_list = ['auc', 'bal_acc', 'f1', 'precision', 'recall', 'specificity']
metrics_df = pd.DataFrame(columns=['Strategy', 'Features', 'Seed'] + metrics_list)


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


def get_split_data_temporal(random_seed):
    train_mask = (dataset['week'] >= 1) & (dataset['week'] <= 12) & dataset['Diagnosis'].isin(['Z00', 'A15'])
    test_mask = (dataset['week'] == 13) & dataset['Diagnosis'].isin(['Z00', 'A15'])

    train_patient_ids_all = dataset[train_mask]['Patient_id'].values
    test_patient_ids = dataset[test_mask]['Patient_id'].values

    np.random.seed(103 * random_seed)
    n_val = int(len(train_patient_ids_all) * 0.15)
    all_train_indices = np.arange(len(train_patient_ids_all))
    val_indices = np.random.choice(all_train_indices, size=n_val, replace=False)
    train_indices = np.delete(all_train_indices, val_indices)

    train_patient_ids = train_patient_ids_all[train_indices]
    val_patient_ids = train_patient_ids_all[val_indices]

    train_Y = dataset[dataset['Patient_id'].isin(train_patient_ids)]['D_bin_class'].values
    val_Y = dataset[dataset['Patient_id'].isin(val_patient_ids)]['D_bin_class'].values
    test_Y = dataset[dataset['Patient_id'].isin(test_patient_ids)]['D_bin_class'].values

    return train_patient_ids, val_patient_ids, test_patient_ids, train_Y, val_Y, test_Y


def build_features(patient_ids, feature_cols):
    return dataset[dataset['Patient_id'].isin(patient_ids)][feature_cols].reset_index(drop=True)


feature_configs = [
    {'name': 'age_only', 'cols': ['Patient_age'], 'cat_idx': []},
    {'name': 'gender_only', 'cols': ['Patient_gender'], 'cat_idx': [0]},
    {'name': 'age_gender', 'cols': ['Patient_age', 'Patient_gender'], 'cat_idx': [1]},
]

print("\n" + "="*60)
print("STRATEGY: temporal, demographic features only")
print("="*60)

for fconfig in feature_configs:
    feature_name = fconfig['name']
    feature_cols = fconfig['cols']
    cat_idx = fconfig['cat_idx']
    print(f"\n--- Features: {feature_name} ({feature_cols}) ---")

    for random_seed in range(16):
        train_pids, val_pids, test_pids, train_Y, val_Y, test_Y = get_split_data_temporal(random_seed)

        if len(np.unique(test_Y)) < 2:
            print(f"  Seed {random_seed}: skipped (single class in test)")
            metrics_df.loc[len(metrics_df.index)] = ['temporal', feature_name, random_seed] + [np.nan] * 6
            continue

        X_train_df = build_features(train_pids, feature_cols)
        X_val_df = build_features(val_pids, feature_cols)
        X_test_df = build_features(test_pids, feature_cols)

        if len(np.unique(val_Y)) < 2:
            val_Y = train_Y[:1]
            X_val_df = X_train_df.iloc[:1].copy()

        model = CatBoostClassifier(
            iterations=300,
            learning_rate=0.05,
            loss_function='Logloss',
            thread_count=8,
            max_depth=5,
            l2_leaf_reg=3,
            early_stopping_rounds=5,
            cat_features=cat_idx if cat_idx else None,
            verbose=False
        )

        train_pool = Pool(X_train_df, train_Y, cat_features=cat_idx if cat_idx else None)
        eval_pool = Pool(X_val_df, val_Y, cat_features=cat_idx if cat_idx else None)
        model.fit(train_pool, eval_set=eval_pool, verbose=False)
        predictions = model.predict_proba(X_test_df)[:, 1]

        metrics_values = calculate_all_metrics(test_Y, predictions)
        metrics_df.loc[len(metrics_df.index)] = ['temporal', feature_name, random_seed] + metrics_values

    valid = metrics_df[metrics_df['Features'] == feature_name].dropna(subset=['auc'])
    if len(valid) > 0:
        print(f"  Mean AUC: {valid['auc'].mean():.4f} +/- {valid['auc'].std():.4f}")

print("\nExperiment completed")

summary_df = metrics_df.dropna(subset=['auc']).groupby(['Strategy', 'Features'])[metrics_list].agg(['mean', 'std']).reset_index()
summary_df.columns = ['Strategy', 'Features'] + [f'{m}_{s}' for m in metrics_list for s in ['mean', 'std']]
summary_df.to_csv('exp_binary_article_catboost_demographic_temporal_summary.csv', index=False)

metrics_df.to_csv('exp_binary_article_catboost_demographic_temporal.csv', index=False)
print("Results saved to exp_binary_article_catboost_demographic_temporal.csv")
