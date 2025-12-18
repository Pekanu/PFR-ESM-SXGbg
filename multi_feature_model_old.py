import argparse
import glob
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, accuracy_score
from transformers import AutoTokenizer, AutoModel
from torch.optim import Adam
from tqdm import tqdm
import yaml
import mlflow
import subprocess
from collections import Counter
from helper import plot_roc_curve, plot_confusion_matrix, plot_loss_curves, set_seeds, EarlyStopper, save_model, Logger
from helper import DD_PATH, EDD_PATH, SCOPE_PATH, TG_PATH
import parse_files as p
from features import bigram_features0, bigram_features1, bigram_features2, bigram_features3, bigram_features4, bigram_features5
from warnings import filterwarnings

filterwarnings("ignore")

# Argument parser
parser = argparse.ArgumentParser(description='Protein Fold Recognition with Multi-Feature Model')
parser.add_argument('--dataset', type=str, choices=['scope', 'dd', 'edd', 'tg'], default='scope', help='Dataset to use')
parser.add_argument('--config', type=str, default=None, help='Path to config.yaml')
args = parser.parse_args()
dataset = args.dataset

# Set seeds for reproducibility
set_seeds(0)

# Default configuration
default_config = {
    'dataset': dataset,
    'model': 'MultiFeature',
    'esm_checkpoint': 'facebook/esm2_t6_8M_UR50D',
    'data_path': {
        'scope': SCOPE_PATH,  # Update with actual path
        'dd': DD_PATH,        # Update with actual path
        'edd': EDD_PATH,      # Update with actual path
        'tg': TG_PATH         # Update with actual path
    },
    'learning_rate': 1e-3,
    'batch_size': 4,
    'max_epochs': 500,
    'patience': 5,
    'min_delta': 0,
    'n_splits': 5,
    'max_length': 512,
    'seqlen': 200,
    'no_filters1': 4,
    'use_cnn': True,
    'use_skipgram': True,
    'rawdata': 'hmm',
    'predtype': 'Fold',
    'clsfeature': False,
    'weight_decay': 1e-3,
    'hidden_dim1': 512,
    'hidden_dim2': 128
}

# Directory setup
base_dir = 'experiments'
model_name = default_config['model']
exp_dir = os.path.join(base_dir, dataset, model_name)
train_dir = os.path.join(exp_dir, 'train')
test_avg_dir = os.path.join(exp_dir, 'test_average')

# Create directories
os.makedirs(exp_dir, exist_ok=True)
os.makedirs(train_dir, exist_ok=True)
os.makedirs(test_avg_dir, exist_ok=True)
random_states = [42, 123, 456, 789, 1010]
for rs in random_states:
    rs_dir = os.path.join(train_dir, str(rs))
    os.makedirs(os.path.join(rs_dir, 'val', 'figures'), exist_ok=True)
    os.makedirs(os.path.join(rs_dir, 'test', 'figures'), exist_ok=True)
    os.makedirs(os.path.join(rs_dir, 'model'), exist_ok=True)

# Initialize logger
log_file = os.path.join(exp_dir, 'output.txt')
logger = Logger(log_file)

# Load or create config.yaml
config_path = os.path.join(exp_dir, 'config.yaml')
if os.path.exists(config_path):
    use_existing = input(f"Existing {config_path} found. Do you want to use it? [Y/N]")
    if use_existing.lower() == "y":
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        logger.print(f"Loaded parameters from existing {config_path}")
    else:
        config = default_config
        with open(config_path, 'w') as f:
            yaml.dump(config, f)
        logger.print(f"Created new {config_path} with default parameters")
else:
    config = default_config
    with open(config_path, 'w') as f:
        yaml.dump(config, f)
    logger.print(f"Created new {config_path} with default parameters")

# Override dataset if specified via argument
config['dataset'] = dataset

# Extract parameters
data_path = config['data_path'][dataset]
esm_checkpoint = config['esm_checkpoint']
learning_rate = config['learning_rate']
batch_size = config['batch_size']
max_epochs = config['max_epochs']
patience = config['patience']
min_delta = config['min_delta']
n_splits = config['n_splits']
max_length = config['max_length']
seqlen = config['seqlen']
no_filters1 = config['no_filters1']
use_cnn = config['use_cnn']
use_skipgram = config['use_skipgram']
rawdata = config['rawdata']
predtype = config['predtype']
clsfeature = config['clsfeature']
weight_decay = config['weight_decay']
hidden_dim1 = config['hidden_dim1']
hidden_dim2 = config['hidden_dim2']

# MLflow setup
experiment_name = f"{dataset}-MultiFeature"
existing_experiment = mlflow.get_experiment_by_name(experiment_name)
if existing_experiment is not None:
    experiment_id = existing_experiment.experiment_id
    overwrite_exp = input(f"DO YOU WANT TO OVERWRITE EXISTING {experiment_name}? [Y/N]")
    if overwrite_exp.lower() == "y":
        logger.print(f"Overwriting existing MLflow experiment: {experiment_name}")
        mlflow.delete_experiment(experiment_id)
        subprocess.run(["mlflow", "gc", "--experiment-ids", experiment_id], check=True)
    else:
        logger.print("Exiting: User chose not to overwrite existing experiment.")
        exit()

mlflow.create_experiment(experiment_name)
mlflow.set_experiment(experiment_name)
logger.print(f"Created new MLflow experiment: {experiment_name}")

# Load and preprocess data
encoder = LabelEncoder()
if dataset == "scope":
    df = pd.read_csv(data_path)
    sequences = df["sequence"].tolist()
    folds = encoder.fit_transform(df["fold"]).tolist()
else:
    sequences, folds = [], []
    with open(data_path, "r") as f:
        for line in f:
            line = line.strip().split()
            sequence = line[1].upper()
            sequences.append(sequence)
            folds.append(int(line[0]))
    folds = encoder.fit_transform(np.array(folds)).tolist()
logger.print(f"Number of sequences: {len(sequences)}")
logger.print(f"Maximum sequence length: {len(max(sequences, key=len))}")
logger.print(f"Number of folds: {len(set(folds))}")

# Initialize ESM-2 tokenizer
esm_tokenizer = AutoTokenizer.from_pretrained(esm_checkpoint, do_lower_case=False)

# Initialize data
labels = []
hmm = []
biGram_features0 = []
biGram_features1 = []
biGram_features2 = []
biGram_features3 = []
biGram_features4 = []
biGram_features5 = []

filelist = glob.glob(f'../data/{dataset}/{rawdata}/*.txt')
if dataset == "scope":
    label_for_seq = pd.read_csv("./astral_2_08_final.csv")
else:
    label_for_seq = p.load_labels(f'../data/{dataset}_{predtype}_labels.txt')

for i in range(0, len(filelist)):
    seq_hmm, prob_hmm, extras_hmm = p.parse_hmm(filelist[i])
    tempseq = seq_hmm.upper()
    if dataset == "scope":
        labels.append(label_for_seq.loc[label_for_seq["sequence"] == tempseq]["fold"].values[0])
    else:
        labels.append(label_for_seq[seq_hmm.upper()])
    norm_hmm = prob_hmm + 0.01
    if len(norm_hmm) < seqlen:
        for j in range(seqlen - len(norm_hmm)):
            norm_hmm = np.concatenate((norm_hmm, norm_hmm[0] * 0))
    else:
        norm_hmm = norm_hmm[:seqlen]
    hmm.append(norm_hmm)
    if use_skipgram:
        biGram_features0.append(bigram_features0(prob_hmm))
        biGram_features1.append(bigram_features1(prob_hmm))
        biGram_features2.append(bigram_features2(prob_hmm))
        biGram_features3.append(bigram_features3(prob_hmm))
        biGram_features4.append(bigram_features4(prob_hmm))
        biGram_features5.append(bigram_features5(prob_hmm))

# Convert to numpy arrays
hmm = np.array(hmm, dtype=np.float32)
labels = np.array(labels)
num_classes = len(np.unique(labels))
foldlabels = pd.get_dummies(labels).values
sequences = np.array(sequences)
if use_skipgram:
    biGram0 = np.array(biGram_features0, dtype=np.float32)
    biGram1 = np.array(biGram_features1, dtype=np.float32)
    biGram2 = np.array(biGram_features2, dtype=np.float32)
    biGram3 = np.array(biGram_features3, dtype=np.float32)
    biGram4 = np.array(biGram_features4, dtype=np.float32)
    biGram5 = np.array(biGram_features5, dtype=np.float32)
else:
    biGram0 = biGram1 = biGram2 = biGram3 = biGram4 = biGram5 = None

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.print(f"Using device: {device}")

# Define CNN model (from notebook)
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.cnn_layers = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=5, stride=5, padding=5),
            nn.BatchNorm2d(4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=3),
        )
        self.flatten = nn.Flatten()

    def forward(self, x):
        x = self.cnn_layers(x)
        x = self.flatten(x)
        return x

# Define NeuralNet model (from notebook)
class NeuralNet(nn.Module):
    def __init__(self, input_dim, hidden_dim1, hidden_dim2, output_dim):
        super(NeuralNet, self).__init__()
        self.layer_1 = nn.Linear(input_dim, hidden_dim1)
        nn.init.kaiming_uniform_(self.layer_1.weight, nonlinearity="tanh")
        self.layer_2 = nn.Linear(hidden_dim1, hidden_dim2)
        nn.init.kaiming_uniform_(self.layer_2.weight, nonlinearity="tanh")
        self.layer_3 = nn.Linear(hidden_dim2, output_dim)
        self.dropout = nn.Dropout(0.1)
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x, labels=None):
        x = nn.functional.tanh(self.layer_1(x))
        x = self.dropout(x)
        x = nn.functional.tanh(self.layer_2(x))
        x = self.dropout(x)
        logits = nn.functional.tanh(self.layer_3(x))
        if labels is not None:
            loss = self.criterion(logits, labels)
            return {"logits": logits, "loss": loss}
        return {"logits": logits}

# Define ProteinDatasetMulti (adapted from old notebook)
class ProteinDatasetMulti(Dataset):
    def __init__(self, sequences, bigrams, hmm, labels, tokenizer, esm_model, cnn_model, esm_input=True):
        self.sequences = sequences
        self.bigrams = bigrams
        self.hmm = hmm
        self.labels = labels
        self.tokenizer = tokenizer
        self.esm_model = esm_model
        self.cnn_model = cnn_model
        self.esm_input = esm_input

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sample = {}
        if torch.is_tensor(idx):
            idx = idx.tolist()
        sequence = self.sequences[idx]
        cnn_out = self.cnn_model(self.hmm[idx].unsqueeze(0).unsqueeze(0))
        bigram0, bigram1, bigram2, bigram3, bigram4, bigram5 = [bigram[idx] for bigram in self.bigrams]
        label = self.labels[idx]
        if self.esm_input:
            self.esm_model.eval()
            with torch.no_grad():
                inputs = self.tokenizer(sequence, return_tensors="pt", max_length=max_length, truncation=True, padding=True)
                inputs = {k: v.to(device) for k, v in inputs.items()}
                esm_hidden_states = self.esm_model(**inputs)
                esm_out = esm_hidden_states.last_hidden_state[:, 0, :]  # [CLS] token
            final_input = torch.cat((esm_out, cnn_out, bigram0, bigram1, bigram2, bigram3, bigram4, bigram5), dim=1)
        else:
            final_input = torch.cat((cnn_out, bigram0, bigram1, bigram2, bigram3, bigram4, bigram5), dim=1)
        sample["input"] = final_input.squeeze(0)
        sample["label"] = label
        return sample

# Start MLflow parent run for training
with mlflow.start_run(run_name="train-val-test") as parent_run:
    # Log parameters
    for key, value in config.items():
        if key != 'data_path':
            mlflow.log_param(key, value)
    mlflow.set_tag("run_type", "parent_train_val_test")
    mlflow.set_tag("dataset", dataset)
    mlflow.set_tag("model", model_name)

    acc_val_rs = []
    acc_test_rs = []
    epochs_per_rs = []
    rs_results = []

    for rs in random_states:
        logger.print(f"Training Random State-{rs}...")

        # Data split: 70-10-20
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=rs)
        train_val_idx, test_idx = next(splitter.split(sequences, folds))

        train_val_labels = np.array(folds)[train_val_idx]
        train_val_seq = np.array(sequences)[train_val_idx]
        splitter_val = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=rs)  # 10/80 = 0.125
        train_idx, val_idx = next(splitter_val.split(train_val_seq, train_val_labels))

        train_idx = train_val_idx[train_idx]
        val_idx = train_val_idx[val_idx]
        test_idx = test_idx
        labels_train = labels[train_idx]

        # Initialize models
        cnn_model = CNN().to(device)
        esm_model = AutoModel.from_pretrained(esm_checkpoint, add_pooling_layer=False).to(device)
        esm_checkpoint_path = f"experiments/{dataset}/ESM-2-Small/train/{rs}/best_model.pth"
        esm_state = torch.load(esm_checkpoint_path)
        state_dict = {k.replace('esm.', ''): v for k, v in esm_state['state_dict'].items() if not k.startswith('classifier')}
        esm_model.load_state_dict(state_dict)
        esm_model.eval()

        # Prepare bigrams
        bigrams = [torch.tensor(biGram0, dtype=torch.float32).to(device),
                   torch.tensor(biGram1, dtype=torch.float32).to(device),
                   torch.tensor(biGram2, dtype=torch.float32).to(device),
                   torch.tensor(biGram3, dtype=torch.float32).to(device),
                   torch.tensor(biGram4, dtype=torch.float32).to(device),
                   torch.tensor(biGram5, dtype=torch.float32).to(device)] if use_skipgram else []

        # Create datasets
        train_dataset = ProteinDatasetMulti(
            sequences[train_idx], bigrams, torch.tensor(hmm[train_idx], dtype=torch.float32).to(device),
            torch.tensor(foldlabels[train_idx], dtype=torch.float32).to(device),
            esm_tokenizer, esm_model, cnn_model, esm_input=True
        )
        val_dataset = ProteinDatasetMulti(
            sequences[val_idx], bigrams, torch.tensor(hmm[val_idx], dtype=torch.float32).to(device),
            torch.tensor(foldlabels[val_idx], dtype=torch.float32).to(device),
            esm_tokenizer, esm_model, cnn_model, esm_input=True
        )
        test_dataset = ProteinDatasetMulti(
            sequences[test_idx], bigrams, torch.tensor(hmm[test_idx], dtype=torch.float32).to(device),
            torch.tensor(foldlabels[test_idx], dtype=torch.float32).to(device),
            esm_tokenizer, esm_model, cnn_model, esm_input=True
        )

        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

        # Initialize NeuralNet
        input_dim = train_dataset[0]["input"].shape[0]
        dnn_model = NeuralNet(input_dim=input_dim, hidden_dim1=hidden_dim1, hidden_dim2=hidden_dim2, output_dim=num_classes).to(device)
        optimizer = Adam(dnn_model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        early_stopper = EarlyStopper(patience=patience, min_delta=min_delta)
        load_file = f"{train_dir}/{rs}/best_dnn_model.pth"

        # Class weights
        class_counts = Counter(labels_train)
        class_weights = {i: len(labels_train) / (num_classes * count) for i, count in class_counts.items()}
        weights = np.array([class_weights.get(i, 1.0) for i in range(num_classes)])
        weights = weights / weights.sum() * num_classes
        class_weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)
        dnn_model.criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

        # Start MLflow child run
        with mlflow.start_run(run_name=f"random_state-{rs}", nested=True) as rs_run:
            mlflow.set_tag("random_state", rs)
            mlflow.set_tag("run_type", "random_state")
            mlflow.set_tag("dataset", dataset)
            mlflow.set_tag("model", model_name)

            # Training loop
            train_losses = []
            val_losses = []
            for epoch in range(max_epochs):
                epoch_train_loss = 0.0
                epoch_train_acc = 0.0
                dnn_model.train()
                for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{max_epochs}"):
                    features = batch["input"].to(device)
                    labels = batch["label"].to(device)
                    optimizer.zero_grad()
                    outputs = dnn_model(features, labels)
                    loss = outputs["loss"]
                    loss.backward()
                    optimizer.step()
                    epoch_train_loss += loss.item()
                    _, predicted = torch.max(outputs["logits"], 1)
                    label_indices = torch.argmax(labels, dim=1)
                    acc = accuracy_score(label_indices.cpu().numpy(), predicted.cpu().numpy())
                    epoch_train_acc += acc

                epoch_train_loss /= len(train_loader)
                epoch_train_acc /= len(train_loader)
                train_losses.append(epoch_train_loss)

                # Validation
                dnn_model.eval()
                epoch_val_loss = 0.0
                epoch_val_acc = 0.0
                y_true = []
                y_pred = []
                y_pred_proba = []
                with torch.no_grad():
                    for batch in val_loader:
                        features = batch["input"].to(device)
                        labels = batch["label"].to(device)
                        outputs = dnn_model(features, labels)
                        loss = outputs["loss"]
                        epoch_val_loss += loss.item()
                        _, predicted = torch.max(outputs["logits"], 1)
                        label_indices = torch.argmax(labels, dim=1)
                        acc = accuracy_score(label_indices.cpu().numpy(), predicted.cpu().numpy())
                        epoch_val_acc += acc
                        y_true.append(label_indices.cpu().numpy())
                        y_pred.append(predicted.cpu().numpy())
                        y_pred_proba.append(torch.softmax(outputs["logits"], dim=1).cpu().numpy())

                epoch_val_loss /= len(val_loader)
                epoch_val_acc /= len(val_loader)
                val_losses.append(epoch_val_loss)

                logger.print(f"Epoch {epoch+1}/{max_epochs} - Train Loss: {epoch_train_loss:.4f}, Train Accuracy: {epoch_train_acc:.4f}, Val Loss: {epoch_val_loss:.4f}, Val Accuracy: {epoch_val_acc:.4f}")

                if not early_stopper.early_stop(epoch_val_loss):
                    save_model(dnn_model, optimizer, load_file)

                if early_stopper.early_stop(epoch_val_loss):
                    logger.print(f"Early stopping at epoch {epoch+1}")
                    epochs_trained = epoch + 1
                    break
                else:
                    epochs_trained = max_epochs

            epochs_per_rs.append(epochs_trained)

            # Plot and log loss curves
            plot_loss_curves(train_losses, val_losses, f"{train_dir}/{rs}/val/figures/loss_curve.png")
            mlflow.log_artifact(f"{train_dir}/{rs}/val/figures/loss_curve.png")

            # Load best model
            state = torch.load(load_file)
            dnn_model.load_state_dict(state['state_dict'])
            dnn_model.eval()

            # Evaluate on validation set
            y_true_val = []
            y_pred_val = []
            y_pred_proba_val = []
            val_loss = 0.0
            val_acc = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    features = batch["input"].to(device)
                    labels = batch["label"].to(device)
                    outputs = dnn_model(features, labels)
                    loss = outputs["loss"]
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs["logits"], 1)
                    label_indices = torch.argmax(labels, dim=1)
                    acc = accuracy_score(label_indices.cpu().numpy(), predicted.cpu().numpy())
                    val_acc += acc
                    y_true_val.append(label_indices.cpu().numpy())
                    y_pred_val.append(predicted.cpu().numpy())
                    y_pred_proba_val.append(torch.softmax(outputs["logits"], dim=1).cpu().numpy())

            val_loss /= len(val_loader)
            val_acc /= len(val_loader)
            y_true_val = np.concatenate(y_true_val)
            y_pred_val = np.concatenate(y_pred_val)
            y_pred_proba_val = np.concatenate(y_pred_proba_val, axis=0)

            precision_val = precision_score(y_true_val, y_pred_val, average='macro', zero_division=0)
            recall_val = recall_score(y_true_val, y_pred_val, average='macro', zero_division=0)
            f1_val = f1_score(y_true_val, y_pred_val, average='macro', zero_division=0)
            auroc_val = roc_auc_score(y_true_val, y_pred_proba_val, multi_class='ovr')

            val_loss_scaled = round(val_loss * 100, 4)
            val_acc_scaled = round(val_acc * 100, 4)
            precision_val_scaled = round(precision_val * 100, 4)
            recall_val_scaled = round(recall_val * 100, 4)
            f1_val_scaled = round(f1_val * 100, 4)
            auroc_val_scaled = round(auroc_val * 100, 4)

            mlflow.log_metric("final_val_loss", val_loss_scaled)
            mlflow.log_metric("final_val_accuracy", val_acc_scaled)
            mlflow.log_metric("val_precision", precision_val_scaled)
            mlflow.log_metric("val_recall", recall_val_scaled)
            mlflow.log_metric("val_f1_score", f1_val_scaled)
            mlflow.log_metric("val_auroc", auroc_val_scaled)
            mlflow.log_metric("epochs_trained", epochs_trained)

            val_results = [{
                'val_loss': val_loss_scaled,
                'val_accuracy': val_acc_scaled,
                'precision': precision_val_scaled,
                'recall': recall_val_scaled,
                'f1_score': f1_val_scaled,
                'auroc': auroc_val_scaled,
                'epochs_trained': epochs_trained
            }]
            val_df = pd.DataFrame(val_results)
            val_df.to_csv(f"{train_dir}/{rs}/val/results.csv", index=False)
            mlflow.log_artifact(f"{train_dir}/{rs}/val/results.csv")

            plot_roc_curve(y_true_val, y_pred_proba_val, num_classes, f"{train_dir}/{rs}/val/figures/roc_curve.png")
            mlflow.log_artifact(f"{train_dir}/{rs}/val/figures/roc_curve.png")

            if num_classes <= 50:
                logger.print(f"Generating confusion matrix for validation set, Random State-{rs} ({num_classes} classes)")
                cm_path_val = f"{train_dir}/{rs}/val/figures/confusion_matrix.png"
                plot_confusion_matrix(y_true_val, y_pred_val, num_classes, cm_path_val)
                mlflow.log_artifact(cm_path_val)
            else:
                logger.print(f"Skipping confusion matrix for validation set, Random State-{rs} ({num_classes} classes, too many for visualization)")

            logger.print(f"Random State-{rs} Validation: [Loss: {val_loss_scaled:.4f}, Accuracy: {val_acc_scaled:.4f}%, Precision: {precision_val_scaled:.4f}%, Recall: {recall_val_scaled:.4f}%, F1: {f1_val_scaled:.4f}%, AUROC: {auroc_val_scaled:.4f}%]")

            # Evaluate on test set
            y_true_test = []
            y_pred_test = []
            y_pred_proba_test = []
            test_loss = 0.0
            test_acc = 0.0
            with torch.no_grad():
                for batch in test_loader:
                    features = batch["input"].to(device)
                    labels = batch["label"].to(device)
                    outputs = dnn_model(features, labels)
                    loss = outputs["loss"]
                    test_loss += loss.item()
                    _, predicted = torch.max(outputs["logits"], 1)
                    label_indices = torch.argmax(labels, dim=1)
                    acc = accuracy_score(label_indices.cpu().numpy(), predicted.cpu().numpy())
                    test_acc += acc
                    y_true_test.append(label_indices.cpu().numpy())
                    y_pred_test.append(predicted.cpu().numpy())
                    y_pred_proba_test.append(torch.softmax(outputs["logits"], dim=1).cpu().numpy())

            test_loss /= len(test_loader)
            test_acc /= len(test_loader)
            y_true_test = np.concatenate(y_true_test)
            y_pred_test = np.concatenate(y_pred_test)
            y_pred_proba_test = np.concatenate(y_pred_proba_test, axis=0)

            precision_test = precision_score(y_true_test, y_pred_test, average='macro', zero_division=0)
            recall_test = recall_score(y_true_test, y_pred_test, average='macro', zero_division=0)
            f1_test = f1_score(y_true_test, y_pred_test, average='macro', zero_division=0)
            auroc_test = roc_auc_score(y_true_test, y_pred_proba_test, multi_class='ovr')

            test_loss_scaled = round(test_loss * 100, 4)
            test_acc_scaled = round(test_acc * 100, 4)
            precision_test_scaled = round(precision_test * 100, 4)
            recall_test_scaled = round(recall_test * 100, 4)
            f1_test_scaled = round(f1_test * 100, 4)
            auroc_test_scaled = round(auroc_test * 100, 4)

            mlflow.log_metric("test_loss", test_loss_scaled)
            mlflow.log_metric("test_accuracy", test_acc_scaled)
            mlflow.log_metric("test_precision", precision_test_scaled)
            mlflow.log_metric("test_recall", recall_test_scaled)
            mlflow.log_metric("test_f1_score", f1_test_scaled)
            mlflow.log_metric("test_auroc", auroc_test_scaled)

            test_results = [{
                'test_loss': test_loss_scaled,
                'test_accuracy': test_acc_scaled,
                'precision': precision_test_scaled,
                'recall': recall_test_scaled,
                'f1_score': f1_test_scaled,
                'auroc': auroc_test_scaled
            }]
            test_df = pd.DataFrame(test_results)
            test_df.to_csv(f"{train_dir}/{rs}/test/results.csv", index=False)
            mlflow.log_artifact(f"{train_dir}/{rs}/test/results.csv")

            plot_roc_curve(y_true_test, y_pred_proba_test, num_classes, f"{train_dir}/{rs}/test/figures/roc_curve.png")
            mlflow.log_artifact(f"{train_dir}/{rs}/test/figures/roc_curve.png")

            if num_classes <= 50:
                logger.print(f"Generating confusion matrix for test set, Random State-{rs} ({num_classes} classes)")
                cm_path_test = f"{train_dir}/{rs}/test/figures/confusion_matrix.png"
                plot_confusion_matrix(y_true_test, y_pred_test, num_classes, cm_path_test)
                mlflow.log_artifact(cm_path_test)
            else:
                logger.print(f"Skipping confusion matrix for test set, Random State-{rs} ({num_classes} classes, too many for visualization)")

            logger.print(f"Random State-{rs} Test: [Loss: {test_loss_scaled:.4f}, Accuracy: {test_acc_scaled:.4f}%, Precision: {precision_test_scaled:.4f}%, Recall: {recall_test_scaled:.4f}%, F1: {f1_test_scaled:.4f}%, AUROC: {auroc_test_scaled:.4f}%]")

            acc_val_rs.append(val_acc_scaled)
            acc_test_rs.append(test_acc_scaled)
            rs_results.append({
                'random_state': rs,
                'val_loss': val_loss_scaled,
                'val_accuracy': val_acc_scaled,
                'val_precision': precision_val_scaled,
                'val_recall': recall_val_scaled,
                'val_f1_score': f1_val_scaled,
                'val_auroc': auroc_val_scaled,
                'test_loss': test_loss_scaled,
                'test_accuracy': test_acc_scaled,
                'test_precision': precision_test_scaled,
                'test_recall': recall_test_scaled,
                'test_f1_score': f1_test_scaled,
                'test_auroc': auroc_test_scaled,
                'epochs_trained': epochs_trained
            })

# Average test results across random states
with mlflow.start_run(run_name="test_average") as avg_run:
    mlflow.set_tag("run_type", "test_average")
    mlflow.set_tag("dataset", dataset)
    mlflow.set_tag("model", model_name)

    test_metrics = {
        'test_loss': [],
        'test_accuracy': [],
        'test_precision': [],
        'test_recall': [],
        'test_f1_score': [],
        'test_auroc': []
    }

    for result in rs_results:
        for metric in test_metrics:
            test_metrics[metric].append(result[metric])

    avg_test_results = []
    for metric in test_metrics:
        mean_value = np.mean(test_metrics[metric])
        std_value = np.std(test_metrics[metric])
        mean_value_scaled = round(mean_value, 4)
        std_value_scaled = round(std_value, 4)
        mlflow.log_metric(f"avg_{metric}", mean_value_scaled)
        mlflow.log_metric(f"std_{metric}", std_value_scaled)
        avg_test_results.append({
            'metric': metric,
            'average': mean_value_scaled,
            'std_dev': std_value_scaled
        })

    avg_test_df = pd.DataFrame(avg_test_results)
    avg_test_df.to_csv(f"{test_avg_dir}/results.csv", index=False)
    mlflow.log_artifact(f"{test_avg_dir}/results.csv")

    logger.print(f"Average Test Results: [Loss: {avg_test_df.loc[avg_test_df['metric'] == 'test_loss', 'average'].iloc[0]:.4f} ± {avg_test_df.loc[avg_test_df['metric'] == 'test_loss', 'std_dev'].iloc[0]:.4f}, "
                 f"Accuracy: {avg_test_df.loc[avg_test_df['metric'] == 'test_accuracy', 'average'].iloc[0]:.4f}% ± {avg_test_df.loc[avg_test_df['metric'] == 'test_accuracy', 'std_dev'].iloc[0]:.4f}, "
                 f"Precision: {avg_test_df.loc[avg_test_df['metric'] == 'test_precision', 'average'].iloc[0]:.4f}% ± {avg_test_df.loc[avg_test_df['metric'] == 'test_precision', 'std_dev'].iloc[0]:.4f}, "
                 f"Recall: {avg_test_df.loc[avg_test_df['metric'] == 'test_recall', 'average'].iloc[0]:.4f}% ± {avg_test_df.loc[avg_test_df['metric'] == 'test_recall', 'std_dev'].iloc[0]:.4f}, "
                 f"F1: {avg_test_df.loc[avg_test_df['metric'] == 'test_f1_score', 'average'].iloc[0]:.4f}% ± {avg_test_df.loc[avg_test_df['metric'] == 'test_f1_score', 'std_dev'].iloc[0]:.4f}, "
                 f"AUROC: {avg_test_df.loc[avg_test_df['metric'] == 'test_auroc', 'average'].iloc[0]:.4f}% ± {avg_test_df.loc[avg_test_df['metric'] == 'test_auroc', 'std_dev'].iloc[0]:.4f}]")

resdata = f"5-random-state accuracy of Protein Fold Prediction using MultiFeature is: {round(np.mean(acc_test_rs), 4)}%\n"
logger.print(resdata)
logger.print(f"5 Random State Validation Accuracies:", acc_val_rs)
logger.print(f"5 Random State Test Accuracies:", acc_test_rs)
logger.print(f"Epochs per Random State:", epochs_per_rs)
logger.print(f"Average Epochs:", int(np.mean(epochs_per_rs)))