import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent.parent.parent / "datasets"

import torch
from torch.utils.data import Dataset, DataLoader, Subset
import json
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, f1_score, precision_score, \
recall_score
from copy import deepcopy

import warnings
warnings.filterwarnings('ignore')

DATASET_CSV = str(DATA_DIR / "dataset_30_01_26_weeks.csv")
DATASET_JSON = str(DATA_DIR / "dataset_dict_30_01_26.json")

class NoseSample(Dataset):
    def __init__(self, json_path: str, label_path: str, weeks: list, diagnoses: list = None):
        super().__init__()
        self.min_sample_length = 180
        self.important_id_list = ['R8', 'R11', 'R12', 'R13', 'R14', 'R15', 'R16', 'R17']
        with open(json_path, 'r') as file:
            data = json.load(file)
        self.__read_labels__(label_path)

        self.channels_list = []
        self.id_list = []
        self.label_list = []

        dataset = pd.read_csv(label_path)
        diag_filter_weeks = dataset[dataset['week'].isin(weeks) & dataset['Diagnosis'].isin(diagnoses)] if diagnoses else dataset[dataset['week'].isin(weeks)]
        split_index = diag_filter_weeks.Patient_id
        split_index = split_index.to_numpy().tolist()
        split_index = [str(x) for x in split_index]

        for study_id in data.keys():
            if study_id in split_index:
                channels = data[study_id]["sensors"][0]["channels"]
                channels = dict([(x["id"], x) for x in channels])
                sample_list = []

                not_enough_length = False
                for channel_id in self.important_id_list:
                    if channel_id not in channels:
                        not_enough_length = True
                        break
                    channels_tensor = torch.FloatTensor(channels[channel_id]["samples"])
                    if channels_tensor.shape[0] < self.min_sample_length:
                        not_enough_length = True
                        break
                    sample_list.append(channels_tensor[:self.min_sample_length])
                if not_enough_length:
                    continue

                pid = int(study_id)
                if pid not in self.id_class_dict:
                    continue
                label = int(self.id_class_dict[pid])

                self.id_list.append(study_id)
                self.channels_list.append(torch.vstack(sample_list))
                self.label_list.append(label)

    def __read_labels__(self, label_path: str):
        dataset = pd.read_csv(label_path)
        dataset_sorted = dataset.sort_values(by='datetime')
        id_for_classes = dataset_sorted['Patient_id']
        classes_list = dataset_sorted['D_bin_class']
        self.id_class_dict = dict(zip(id_for_classes, classes_list))
        return self.id_class_dict

    def __getitem__(self, index):
        serie = self.channels_list[index]
        serie = serie.t()
        label = self.label_list[index]
        return serie, label

    def __len__(self):
        return len(self.channels_list)


class MultiChannelLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, dropout_rate=0.2, input_dropout=0.3):
        super(MultiChannelLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.input_dropout = nn.Dropout(input_dropout)
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout_rate)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.input_dropout(x)
        out, (hn, cn) = self.lstm(x)
        last_time_step_out = out[:, -1, :]
        final_output = self.fc(last_time_step_out)
        return final_output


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


if __name__ == "__main__":
    json_path = DATASET_JSON
    label_path = DATASET_CSV

    train_weeks = list(range(1, 13))
    test_weeks = [13]
    diagnoses = ['Z00', 'A15']

    nose_dataset_train_full = NoseSample(json_path, label_path, train_weeks, diagnoses)
    nose_dataset_test = NoseSample(json_path, label_path, test_weeks, diagnoses)

    print(f"Train pool: {len(nose_dataset_train_full)}, Test: {len(nose_dataset_test)}")

    INPUT_DIM = 8
    HIDDEN_DIM = 128
    NUM_LAYERS = 3
    OUTPUT_DIM = 1
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {DEVICE}")

    BATCH_SIZE = 16
    pos_weight = torch.tensor([3.4]).to(DEVICE)
    loss_funct = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    metrics_list = ['auc', 'bal_acc', 'f1', 'precision', 'recall', 'specificity']
    metrics_df_rows = []

    best_auc_list = []
    for random_seed in range(16):
        np.random.seed(103 * random_seed)
        torch.manual_seed(103 * random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(103 * random_seed)

        n_total = len(nose_dataset_train_full)
        n_val = int(n_total * 0.15)
        indices = np.arange(n_total)
        np.random.shuffle(indices)
        val_indices = indices[:n_val]
        train_indices = indices[n_val:]

        train_dataset = Subset(nose_dataset_train_full, train_indices.tolist())
        val_dataset = Subset(nose_dataset_train_full, val_indices.tolist())

        nose_dataloader_train = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        nose_dataloader_val = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
        nose_dataloader_test = DataLoader(nose_dataset_test, batch_size=BATCH_SIZE, shuffle=False)

        model = MultiChannelLSTM(INPUT_DIM, HIDDEN_DIM, NUM_LAYERS, OUTPUT_DIM)
        model = model.to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01)

        best_val_auc = 0
        best_model = None
        for epoch in range(5):
            model.train()
            loss_list = []
            for batch, label in nose_dataloader_train:
                batch = batch.to(DEVICE)
                label = label.to(torch.float32).to(DEVICE)
                prediction = model(batch)
                loss = loss_funct(prediction.squeeze(1), label)
                optimizer.zero_grad()
                loss_list.append(loss.item())
                loss.backward()
                optimizer.step()

            model.eval()
            val_pred_list = []
            val_label_list = []
            with torch.no_grad():
                for batch, label in nose_dataloader_val:
                    batch = batch.to(DEVICE)
                    label = label.to(torch.float32).to(DEVICE)
                    prediction = model(batch)
                    val_pred_list.append(prediction.detach().cpu())
                    val_label_list.append(label.detach().cpu())

            if val_pred_list:
                val_preds = torch.vstack(val_pred_list).squeeze(1).numpy()
                val_labels = torch.hstack(val_label_list).numpy()
                if len(np.unique(val_labels)) > 1:
                    val_auc = roc_auc_score(val_labels, val_preds)
                else:
                    val_auc = 0.5
                if epoch > 2 and val_auc > best_val_auc:
                    best_val_auc = val_auc
                    best_model = deepcopy(model)

        if best_model is None:
            best_model = deepcopy(model)

        best_model.eval()
        test_pred_list = []
        test_label_list = []
        with torch.no_grad():
            for batch, label in nose_dataloader_test:
                batch = batch.to(DEVICE)
                label = label.to(torch.float32).to(DEVICE)
                prediction = best_model(batch)
                test_pred_list.append(prediction.detach().cpu())
                test_label_list.append(label.detach().cpu())

        test_preds = torch.vstack(test_pred_list).squeeze(1).numpy()
        test_labels = torch.hstack(test_label_list).numpy()

        metrics_values = calculate_all_metrics(test_labels, test_preds)
        metrics_df_rows.append(['temporal', random_seed] + metrics_values)
        print(f"Seed {random_seed}: AUC={metrics_values[0]:.4f}, Bal Acc={metrics_values[1]:.4f}, Val AUC={best_val_auc:.4f}")

    metrics_df = pd.DataFrame(metrics_df_rows, columns=['Strategy', 'Seed'] + metrics_list)
    summary_df = metrics_df.groupby(['Strategy'])[metrics_list].agg(['mean', 'std']).reset_index()
    summary_df.columns = ['Strategy'] + [f'{m}_{s}' for m in metrics_list for s in ['mean', 'std']]

    metrics_df.to_csv('exp_binary_article_lstm_temporal.csv', index=False)
    summary_df.to_csv('exp_binary_article_lstm_temporal_summary.csv', index=False)
    print(f"\nFinal: AUC={summary_df['auc_mean'].iloc[0]:.3f} +/- {summary_df['auc_std'].iloc[0]:.3f}")
    print("Results saved to exp_binary_article_lstm_temporal.csv")
