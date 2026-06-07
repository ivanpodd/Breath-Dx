import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent.parent.parent / "datasets"

import json
import random
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, f1_score, precision_score, \
recall_score
from sklearn.preprocessing import minmax_scale

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

from sktime.classification.deep_learning.inceptiontime import InceptionTimeClassifier

import tensorflow as tf

dataset = pd.read_csv(str(DATA_DIR / "dataset_30_01_26_weeks.csv"))

with open(str(DATA_DIR / "dataset_dict_30_01_26.json")) as infile:
    data_save_dict = json.load(infile)

live_channels = set(['R11', 'R12', 'R13', 'R14', 'R15', 'R16', 'R17', 'R2', 'R3', 'R5', 'R8'])

pid2data = {}
for key in data_save_dict:
    row_data = []
    valid = True
    for channel in data_save_dict[key]['sensors'][0]['channels']:
        if channel['id'] in live_channels:
            if len(channel['samples']) < 357:
                valid = False
                break
            channel_data = minmax_scale(channel['samples'], axis=0)
            row_data.append(pd.Series(channel_data[:357]))
    if valid and len(row_data) == 11:
        pid2data[key] = row_data

print(f"pid2data size: {len(pid2data)}")

n_samples = dataset.Patient_id.shape[0]
print(f'Dataset has {n_samples} patients')

n_splits = 5
seed = 42
random.seed(seed)
np.random.seed(seed)
tf.random.set_seed(seed)

metrics_list = ['auc', 'bal_acc', 'f1', 'precision', 'recall', 'specificity']
metrics_df = pd.DataFrame(columns=['Strategy', 'Seed'] + metrics_list)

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

train_mask = (dataset['week'] >= 1) & (dataset['week'] <= 12) & dataset['Diagnosis'].isin(['Z00', 'A15'])
test_mask = (dataset['week'] == 13) & dataset['Diagnosis'].isin(['Z00', 'A15'])

train_patient_ids_all = dataset[train_mask]['Patient_id'].values
test_patient_ids = dataset[test_mask]['Patient_id'].values

print(f"Train pool: {len(train_patient_ids_all)}, Test: {len(test_patient_ids)}")

print("\n" + "="*60)
print("STRATEGY: temporal")
print("  A15: week 12 -> train, week 13 -> test")
print("  Z00: weeks 1-12 -> train, week 13 -> test")
print("="*60)

for random_seed in range(n_splits):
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

    y_train = np.array(['class1' if j else 'class0' for j in train_Y])
    y_val = np.array(['class1' if j else 'class0' for j in val_Y])
    y_test = np.array(['class1' if j else 'class0' for j in test_Y])

    rows = []
    valid_train_y = []
    for i, y_label in zip(train_patient_ids, y_train):
        i = str(i)
        if i in pid2data:
            rows.append(pid2data[i])
            valid_train_y.append(y_label)
    X_train = pd.DataFrame(rows, columns=['dim_' + str(j) for j in range(11)])
    y_train = np.array(valid_train_y)

    rows = []
    valid_test_y = []
    for i, y_label in zip(test_patient_ids, y_test):
        i = str(i)
        if i in pid2data:
            rows.append(pid2data[i])
            valid_test_y.append(y_label)
    X_test = pd.DataFrame(rows, columns=['dim_' + str(j) for j in range(11)])
    y_test = np.array(valid_test_y)

    network = InceptionTimeClassifier(n_epochs=70, verbose=False, random_state=42)
    network.fit(X_train, y_train)

    pred = network.predict_proba(X_test)

    gt_y = np.array([int(j[-1]) for j in y_test])
    metrics_values = calculate_all_metrics(gt_y, pred[:, 1])
    metrics_df.loc[len(metrics_df.index)] = ['temporal', random_seed] + metrics_values

    print(f"Seed {random_seed}: AUC={metrics_values[0]:.4f}, Bal Acc={metrics_values[1]:.4f}")

print("\nExperiment completed")

summary_df = metrics_df.groupby(['Strategy'])[metrics_list].agg(['mean', 'std']).reset_index()
summary_df.columns = ['Strategy'] + [f'{m}_{s}' for m in metrics_list for s in ['mean', 'std']]
summary_df.to_csv('exp_binary_article_incTime_temporal_summary.csv', index=False)

metrics_df.to_csv('exp_binary_article_incTime_temporal.csv', index=False)
print("Results saved to exp_binary_article_incTime_temporal.csv")