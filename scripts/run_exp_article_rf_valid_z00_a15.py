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
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import clone

from utils import *

import warnings
warnings.filterwarnings('ignore')

def random_forest_with_early_stopping(X_train, y_train, X_val, y_val,
                                    max_estimators=1000, patience=30):

    model = RandomForestClassifier(
        n_estimators=1,
        criterion='gini',
        max_depth=8,
        class_weight='balanced',
        random_state=42,
        verbose=0, n_jobs=8,)

    best_score = -np.inf
    best_model = None
    no_improvement_count = 0

    validation_scores = []
    model.fit(X_train, y_train)
    val_score = model.score(X_val, y_val)
    validation_scores.append(val_score)

    for n_estimators in range(2, max_estimators + 1):
        model.set_params(n_estimators=n_estimators, warm_start=True,)
        model.fit(X_train, y_train)

        val_score = model.score(X_val, y_val)
        validation_scores.append(val_score)

        if val_score > best_score + 0.0001:
            best_score = val_score
            best_n_est = n_estimators
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        if no_improvement_count >= patience:
            best_model = clone(model)
            best_model.set_params(n_estimators=best_n_est)
            best_model.fit(X_train, y_train)
            break

        if n_estimators % 50 == 0:
            print(f"Estimators: {n_estimators}, Val Score: {val_score:.4f}")

    return best_model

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
metrics_df = pd.DataFrame(columns=['Strategy', 'Method', 'Seed'] + metrics_list)

def calculate_all_metrics(Y_true, predictions):
    auc = roc_auc_score(Y_true, predictions)
    pred_binary = (predictions > 0.5).astype(int)
    bal_acc = balanced_accuracy_score(Y_true, pred_binary)
    f1 = f1_score(Y_true, pred_binary)
    precision = precision_score(Y_true, pred_binary)
    recall = recall_score(Y_true, pred_binary)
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

print("\n" + "="*60)
print("STRATEGY: temporal")
print("  A15: week 12 -> train, week 13 -> test")
print("  Z00: weeks 1-12 -> train, week 13 -> test")
print("="*60)

for pset in params_sets:
    norm_sample = pset['norm_sample']
    method = pset['method']
    scale_pat = pset['scale_pat']
    print(f"\nMethod: {method}")

    for random_seed in range(16):
        train_patient_ids, val_patient_ids, test_patient_ids, train_Y, val_Y, test_Y = get_split_data_temporal(random_seed)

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

        model = random_forest_with_early_stopping(
            X_train_split, Y_train_split, X_val_split, Y_val_split,
            max_estimators=1000, patience=50,)

        predictions = model.predict_proba(X_test_split)[:, 1]

        metrics_values = calculate_all_metrics(Y_test_split, predictions)
        metrics_df.loc[len(metrics_df.index)] = ['temporal', method, random_seed] + metrics_values

    last_idx = min(16, len(metrics_df)); print(f"  Last seed AUC={metrics_df.iloc[-1]['auc']:.4f}")

print("\nExperiment completed")

summary_df = metrics_df.groupby(['Strategy', 'Method'])[metrics_list].agg(['mean', 'std']).reset_index()
summary_df.columns = ['Strategy', 'Method'] + [f'{m}_{s}' for m in metrics_list for s in ['mean', 'std']]
summary_df.to_csv('exp_binary_article_rf_temporal_summary.csv', index=False)

metrics_df.to_csv('exp_binary_article_rf_temporal.csv', index=False)
print("Results saved to exp_binary_article_rf_temporal.csv")