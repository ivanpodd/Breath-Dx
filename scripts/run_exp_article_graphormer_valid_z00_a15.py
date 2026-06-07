import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent.parent.parent / "datasets"

import torch
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["USE_NCCL"] = "0"
os.environ["TORCH_DISTRIBUTED_DEBUG"] = "OFF"

from transformers.models.graphormer.collating_graphormer import GraphormerDataCollator, preprocess_item
from transformers import GraphormerForGraphClassification, set_seed

import json
import numpy as np
import pandas as pd
import math
from typing import Dict

from datasets import DatasetDict
from transformers.models.graphormer.collating_graphormer import preprocess_item, GraphormerDataCollator
from transformers import GraphormerForGraphClassification, TrainingArguments, Trainer, TrainerCallback
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score, precision_score, recall_score

import warnings
warnings.filterwarnings('ignore')

from utils import *
from utils.graph_utils import *

DATASET_CSV = str(DATA_DIR / "dataset_30_01_26_weeks.csv")
DATASET_JSON = str(DATA_DIR / "dataset_dict_30_01_26.json")


def _unwrap_to_numpy(x):
    while isinstance(x, (list, tuple)):
        if len(x) == 0:
            return None
        x = x[0]
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return x


def compute_metrics_binary(eval_pred):
    preds, labels = eval_pred
    logits = _unwrap_to_numpy(preds)
    y = _unwrap_to_numpy(labels)

    if logits is None or y is None:
        return {"roc_auc": float("nan")}

    y = np.asarray(y).astype(float).ravel()
    mask = ~np.isnan(y)
    y = y[mask]

    logits = np.asarray(logits)
    if logits.ndim == 2 and logits.shape[1] == 2:
        m = logits.max(axis=1, keepdims=True)
        e = np.exp(logits - m)
        probs1 = (e[:, 1] / e.sum(axis=1))[mask]
    else:
        z = logits.squeeze()
        probs1 = (1.0 / (1.0 + np.exp(-z)))[mask]

    if len(np.unique(y)) < 2:
        return {"roc_auc": float("nan")}

    y_int = y.astype(int)
    pred_binary = (probs1 > 0.5).astype(int)
    auc = roc_auc_score(y_int, probs1)
    bal_acc = balanced_accuracy_score(y_int, pred_binary)
    f1 = f1_score(y_int, pred_binary, zero_division=0)
    precision = precision_score(y_int, pred_binary, zero_division=0)
    recall = recall_score(y_int, pred_binary, zero_division=0)
    tn = np.sum((y_int == 0) & (pred_binary == 0))
    fp = np.sum((y_int == 0) & (pred_binary == 1))
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "roc_auc": auc,
        "bal_acc": bal_acc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
    }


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


norm_sample = False
scale_pat = False

n_splits = 5

dataset = pd.read_csv(DATASET_CSV)

with open(DATASET_JSON) as infile:
    data_save_dict = json.load(infile)

n_samples = dataset.Patient_id.shape[0]
print(f'Dataset has {n_samples} patients')

train_mask = (dataset['week'] >= 1) & (dataset['week'] <= 12) & dataset['Diagnosis'].isin(['Z00', 'A15'])
test_mask = (dataset['week'] == 13) & dataset['Diagnosis'].isin(['Z00', 'A15'])

train_val_ind_all = np.array(dataset[train_mask]['Patient_id'])
test_ind = np.array(dataset[test_mask]['Patient_id'])

Y_test_raw = dataset[dataset['Patient_id'].isin(test_ind)]['D_bin_class'].values
targets_test = list(Y_test_raw)

X_test = get_data(data_save_dict, np.tile(test_ind, 1), filter=False, norm_sample=norm_sample, features=FEATURES, delimeter=1.0)

print(f"Train pool: {len(train_val_ind_all)}, Test: {len(test_ind)}")
print(f"Test Z00={np.sum(np.array(targets_test)==0)}, A15={np.sum(np.array(targets_test)==1)}")

metrics_list = ['auc', 'bal_acc', 'f1', 'precision', 'recall', 'specificity']
metrics_df_rows = []

for random_seed in range(n_splits):
    np.random.seed(103 * random_seed)

    n_val = int(len(train_val_ind_all) * 0.15)
    indices = np.random.choice(len(train_val_ind_all), size=n_val, replace=False)
    val_label = train_val_ind_all[indices]
    train_label = np.delete(train_val_ind_all, indices, axis=0)

    Y_train = np.array(dataset[dataset['Patient_id'].isin(train_label)]['D_bin_class'].values)
    Y_val = np.array(dataset[dataset['Patient_id'].isin(val_label)]['D_bin_class'].values)

    X_train = get_data(data_save_dict, np.tile(train_label, 1), filter=False, norm_sample=False, features=FEATURES, delimeter=1.0)
    X_val = get_data(data_save_dict, np.tile(val_label, 1), filter=False, norm_sample=False, features=FEATURES, delimeter=1.0)

    ds_dict = make_graphormer_datasetdict((X_train, X_val, X_test), (Y_train, Y_val, np.array(targets_test)), make_bins=True)

    ds = ds_dict
    print({k: len(v) for k, v in ds.items()})

    def remat(d): return d.select(range(len(d)))
    ds = DatasetDict({k: remat(v) for k, v in ds.items()})

    set_seed(42)

    model = GraphormerForGraphClassification.from_pretrained(
        "clefourrier/pcqm4mv2_graphormer_base",
        num_classes=2,
        ignore_mismatched_sizes=True,
    )

    collator = GraphormerDataCollator(on_the_fly_processing=True)

    args = TrainingArguments(
        output_dir="out_graphormer",
        learning_rate=8e-5,
        lr_scheduler_type="cosine",
        num_train_epochs=30,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        auto_find_batch_size=True,
        warmup_steps=300,
        fp16=True,
        remove_unused_columns=False,
        dataloader_num_workers=4,
        logging_strategy="epoch",
        evaluation_strategy="epoch",
        save_strategy="no",
        report_to=[],
        seed=42,
        local_rank=-1,
    )

    trainer = MyTrainer(
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        data_collator=collator,
        compute_metrics=compute_metrics_binary,
        callbacks=[EpochPrinter()],
    )

    print(len(ds["train"]), len(ds["validation"]))
    train_results = trainer.train()

    test_metrics = trainer.evaluate(eval_dataset=ds['test'])
    print(f"Test metrics for seed {random_seed}:", test_metrics)

    probs = trainer.predict(ds['test']).predictions
    if isinstance(probs, tuple):
        probs = probs[0]
    if probs.ndim == 2 and probs.shape[1] == 2:
        m = probs.max(axis=1, keepdims=True)
        e = np.exp(probs - m)
        probs1 = e[:, 1] / e.sum(axis=1)
    else:
        probs1 = 1.0 / (1.0 + np.exp(-probs.squeeze()))

    metrics_values = calculate_all_metrics(np.array(targets_test), probs1)
    metrics_df_rows.append(['temporal', random_seed] + metrics_values)
    print(f"Seed {random_seed}: AUC={metrics_values[0]:.4f}, Bal Acc={metrics_values[1]:.4f}")

metrics_df = pd.DataFrame(metrics_df_rows, columns=['Strategy', 'Seed'] + metrics_list)
summary_df = metrics_df.groupby(['Strategy'])[metrics_list].agg(['mean', 'std']).reset_index()
summary_df.columns = ['Strategy'] + [f'{m}_{s}' for m in metrics_list for s in ['mean', 'std']]

metrics_df.to_csv('exp_binary_article_graphormer_temporal.csv', index=False)
summary_df.to_csv('exp_binary_article_graphormer_temporal_summary.csv', index=False)
print(f"\nFinal: AUC={summary_df['auc_mean'].iloc[0]:.3f} +/- {summary_df['auc_std'].iloc[0]:.3f}")
print("Results saved to exp_binary_article_graphormer_temporal.csv")
