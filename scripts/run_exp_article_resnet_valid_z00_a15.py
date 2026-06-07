import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent.parent.parent / "datasets"

import os
import random
from datetime import datetime
from collections import Counter

import numpy as np
import pandas as pd

from sklearn.preprocessing import minmax_scale
from sklearn.preprocessing import PolynomialFeatures
from sklearn import model_selection
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score, precision_score, recall_score
from sklearn.metrics import precision_recall_fscore_support

import matplotlib.pyplot as plt

import pywt
from scipy.signal import medfilt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models

import json

from utils.conv_models import *

DATASET_CSV = str(DATA_DIR / "dataset_30_01_26_weeks.csv")
DATASET_JSON = str(DATA_DIR / "dataset_dict_30_01_26.json")

def seed_everything(seed, workers: bool = False) -> int:
    os.environ["PL_GLOBAL_SEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    os.environ["PL_SEED_WORKERS"] = f"{int(workers)}"
    print(f'seed is set to {seed}')

df = pd.read_csv(DATASET_CSV)

pid2icd = {}
for i, v in zip(df.Patient_id.values, df.Diagnosis.values):
    pid2icd[i] = v.split(' ')[-1]

pid2week = {}
for i, w in zip(df.Patient_id.values, df['week'].values):
    pid2week[i] = int(w)

data = pd.read_json(DATASET_JSON)

live_channels = []
for i, (patient_id, value) in enumerate(zip(data.columns, data.values[-1])):
    valid_channels = set()
    for channel_dict in value[0]['channels']:
        cid = channel_dict['id']
        sig_unique = len(set(channel_dict['samples']))
        if sig_unique != 1:
            valid_channels.add(cid)
    live_channels.append(valid_channels)
union = set.intersection(*live_channels)

pid2data = {}
for i, (patient_id, value) in enumerate(zip(data.columns, data.values[-1])):
    pid2data[patient_id] = []
    for channel_dict in value[0]['channels']:
        cid = channel_dict['id']
        if cid in union:
            series = channel_dict['samples']

            coeffs = pywt.wavedec(series, 'db4', level=4)
            coeffs[1:] = [np.zeros_like(c) for c in coeffs[1:]]
            smoothed_data = pywt.waverec(coeffs, 'db4')

            if True:
                result_data = minmax_scale(smoothed_data, axis=0)
            else:
                result_data = smoothed_data

            pid2data[patient_id].append(result_data)
    pid2data[patient_id] = np.array(pid2data[patient_id])

original_data = pid2data[list(pid2data.keys())[0]]
poly = PolynomialFeatures(degree=3, include_bias=False, interaction_only=False)
poly.fit_transform(original_data.T).T

seed_everything(369)

n_new_channels = 256
n_base_channels = 374

weights = np.random.uniform(-13, 13, (n_new_channels, n_base_channels))

pid2data_ext = {}
for pid in pid2data:
    original_data = pid2data[pid]
    poly_features = poly.transform(original_data.T).T

    extended_features = np.vstack([original_data, poly_features])

    new_channels = np.dot(weights, extended_features)

    final_data = np.vstack(
        [original_data, new_channels]
    )

    final_data = (final_data - np.mean(final_data, axis=1, keepdims=True)) / np.std(final_data, axis=1, keepdims=True)

    pid2data_ext[pid] = final_data

n_channels = final_data.shape[0]

target_codes = ['Z00', 'A15']
code2id = {v: i for i, v in enumerate(target_codes)}
id2code = {code2id[key]: key for key in code2id}

train_weeks = set(range(1, 13))
test_weeks = set([13])

train_ids, test_ids = [], []
for pid in pid2data_ext.keys():
    if pid in pid2week:
        week = pid2week[pid]
        if pid2icd[pid] in code2id:
            if week in train_weeks:
                train_ids.append(pid)
            elif week in test_weeks:
                test_ids.append(pid)

print(f"Train pool: {len(train_ids)}, Test: {len(test_ids)}")

print('Constructing dataset')
X, y, ids = [], [], []
for pid in pid2data_ext:
    h, w = pid2data_ext[pid].shape
    if h == n_channels and w >= 358 and pid in pid2icd and pid2icd[pid] in code2id:
        X.append(pid2data_ext[pid][:, :358])
        code = pid2icd[pid]
        y.append(code2id[code])
        ids.append(pid)

print(len(X), len(y), len(ids))
X = np.array(X).astype(np.float32)
y = np.array(y)
ids = np.array(ids)
print(X.shape, y.shape, ids.shape)

seed_everything(369)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    torch.cuda.manual_seed(369)
torch.backends.cudnn.enabled = True
torch.backends.cudnn.deterministic = True
print(f"Device: {device}")

metrics_list = ['auc', 'bal_acc', 'f1', 'precision', 'recall', 'specificity']
metrics_df_rows = []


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


test_mask = np.isin(ids, test_ids)
X_test, y_test = X[test_mask], y[test_mask]
y_test_bin = (y_test == code2id['A15']).astype(np.int64)

dataset_test = CustomDataset_ResNet(X_test, y_test_bin, transform=transform_resnet)
test_loader = DataLoader(dataset_test, batch_size=16, shuffle=False, num_workers=8)

train_pool_mask = np.isin(ids, train_ids)
ids_train_pool = ids[train_pool_mask]
X_train_pool = X[train_pool_mask]
y_train_pool = y[train_pool_mask]

print(f"Train pool: {len(ids_train_pool)}, Test: {len(test_ids)}")
print(f"Test Z00={np.sum(y_test_bin==0)}, A15={np.sum(y_test_bin==1)}")

for random_seed in range(16):
    np.random.seed(103 * random_seed)
    torch.manual_seed(103 * random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(103 * random_seed)

    n_val = int(len(ids_train_pool) * 0.15)
    indices = np.arange(len(ids_train_pool))
    np.random.shuffle(indices)
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]

    X_train, X_val = X_train_pool[train_indices], X_train_pool[val_indices]
    y_train, y_val = y_train_pool[train_indices], y_train_pool[val_indices]
    y_train_bin = (y_train == code2id['A15']).astype(np.int64)
    y_val_bin = (y_val == code2id['A15']).astype(np.int64)

    dataset_train = CustomDataset_ResNet(X_train, y_train_bin, transform=transform_resnet)
    dataset_val = CustomDataset_ResNet(X_val, y_val_bin, transform=transform_resnet)

    train_loader = DataLoader(dataset_train, batch_size=16, shuffle=True, num_workers=8)
    val_loader = DataLoader(dataset_val, batch_size=16, shuffle=False, num_workers=8)

    model = ResNet4Nose(num_classes=2).to(device)
    pos_weight = torch.tensor([1.0, 3.4]).to(device)
    criterion = nn.CrossEntropyLoss(weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=5e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40)

    num_epochs = 40
    best_val_auc = 0.0
    best_path = "resnet_best.pth"

    for epoch in range(num_epochs):
        model.train()
        tr_loss_sum, tr_count = 0.0, 0
        outputs, targets = [], []
        for batch_idx, (data_batch, target) in enumerate(train_loader):
            data_batch, target = data_batch.to(device), target.to(device, dtype=torch.long)
            optimizer.zero_grad()
            output = model(data_batch)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            bs = data_batch.size(0)
            tr_loss_sum += loss.item() * bs
            outputs.append(output)
            targets.append(target)
            tr_count += bs

        tr_loss = tr_loss_sum / tr_count
        outputs, targets = torch.cat(outputs), torch.cat(targets)
        tr_auc = roc_auc(outputs, targets)

        model.eval()
        val_loss_sum, val_count = 0.0, 0
        outputs, targets = [], []
        with torch.no_grad():
            for data_batch, target in val_loader:
                data_batch, target = data_batch.to(device), target.to(device, dtype=torch.long)
                output = model(data_batch)
                loss = criterion(output, target)
                bs = data_batch.size(0)
                val_loss_sum += loss.item() * bs
                outputs.append(output)
                targets.append(target)
                val_count += bs

        val_loss = val_loss_sum / val_count
        outputs, targets = torch.cat(outputs), torch.cat(targets)
        val_auc = roc_auc(outputs, targets)

        scheduler.step()

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save({
                "model_state": model.state_dict(),
                "val_auc": best_val_auc,
                "epoch": epoch,
            }, best_path)

    model.load_state_dict(torch.load(best_path)['model_state'])
    model.eval()
    outputs, targets = [], []
    with torch.no_grad():
        for data_batch, target in test_loader:
            data_batch, target = data_batch.to(device), target.to(device, dtype=torch.long)
            output = model(data_batch)
            outputs.append(output)
            targets.append(target)

    outputs, targets = torch.cat(outputs), torch.cat(targets)
    probs = F.softmax(outputs, dim=1)[:, 1].cpu().numpy()
    y_true = targets.cpu().numpy()

    metrics_values = calculate_all_metrics(y_true, probs)
    metrics_df_rows.append(['temporal', random_seed] + metrics_values)
    print(f"Seed {random_seed}: AUC={metrics_values[0]:.4f}, Bal Acc={metrics_values[1]:.4f}, Val AUC={best_val_auc:.4f}")

metrics_df = pd.DataFrame(metrics_df_rows, columns=['Strategy', 'Seed'] + metrics_list)
summary_df = metrics_df.groupby(['Strategy'])[metrics_list].agg(['mean', 'std']).reset_index()
summary_df.columns = ['Strategy'] + [f'{m}_{s}' for m in metrics_list for s in ['mean', 'std']]

metrics_df.to_csv('exp_binary_article_resnet_temporal.csv', index=False)
summary_df.to_csv('exp_binary_article_resnet_temporal_summary.csv', index=False)
print(f"\nFinal: AUC={summary_df['auc_mean'].iloc[0]:.3f} +/- {summary_df['auc_std'].iloc[0]:.3f}")
print("Results saved to exp_binary_article_resnet_temporal.csv")
