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
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from torch.optim import Adam
from tqdm import tqdm
import yaml
import mlflow
import subprocess
from collections import Counter
from helper import plot_roc_curve, plot_confusion_matrix, plot_loss_curves, set_seeds, EarlyStopper, save_model, Logger, ProteinDataset, DD_PATH, EDD_PATH, SCOPE_PATH, TG_PATH
import parse_files as p
from features import bigram_features0, bigram_features1, bigram_features2, bigram_features3, bigram_features4, bigram_features5
from helper import SXGbgFoldModel, SimpleDNN
from warnings import filterwarnings

filterwarnings("ignore")

# Argument parser
parser = argparse.ArgumentParser(description='Protein Fold Recognition with ESMxSXGbg Model')
parser.add_argument('--dataset', type=str, choices=['scope', 'dd', 'edd', 'tg'], default='scope', help='Dataset to use')
parser.add_argument('--config', type=str, default=None, help='Path to config.yaml')
args = parser.parse_args()
dataset = args.dataset

# Set seeds for reproducibility
set_seeds(0)

# Default configuration
default_config = {
    'dataset': dataset,
    'model': 'ESMxSXGbg',
    'esm_checkpoint': 'facebook/esm2_t6_8M_UR50D',
    'data_path': {
        'scope': SCOPE_PATH,
        'dd': DD_PATH,
        'edd': EDD_PATH,
        'tg': TG_PATH
    },
    'learning_rate': 1e-3,
    'batch_size': 8,
    'max_epochs': 100,
    'patience': 5,
    'min_delta': 0,
    'n_splits': 5,
    'max_length': 512,
    'freeze_backbone': False,
    'seqlen': 200,
    'no_filters1': 4,
    'use_cnn': True,
    'use_skipgram': True,
    'rawdata': 'hmm',
    'predtype': 'Fold',
    'clsfeature': False,
    'weight_decay': 1e-3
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
freeze_backbone = config['freeze_backbone']
seqlen = config['seqlen']
no_filters1 = config['no_filters1']
use_cnn = config['use_cnn']
use_skipgram = config['use_skipgram']
rawdata = config['rawdata']
predtype = config['predtype']
clsfeature = config['clsfeature']
weight_decay = config['weight_decay']

# MLflow setup
experiment_name = f"{dataset}-ESMxSXGbg"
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

# Initialize SXGbg-Fold data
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
    if rawdata == 'hmm':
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
            if clsfeature:
                biGram_features0.append(np.append(bigram_features0(prob_hmm), p.get_class_label(dataset, label_for_seq[tempseq])))
                biGram_features1.append(np.append(bigram_features1(prob_hmm), p.get_class_label(dataset, label_for_seq[tempseq])))
                biGram_features2.append(np.append(bigram_features2(prob_hmm), p.get_class_label(dataset, label_for_seq[tempseq])))
                biGram_features3.append(np.append(bigram_features3(prob_hmm), p.get_class_label(dataset, label_for_seq[tempseq])))
                biGram_features4.append(np.append(bigram_features4(prob_hmm), p.get_class_label(dataset, label_for_seq[tempseq])))
                biGram_features5.append(np.append(bigram_features5(prob_hmm), p.get_class_label(dataset, label_for_seq[tempseq])))
            else:
                biGram_features0.append(bigram_features0(prob_hmm))
                biGram_features1.append(bigram_features1(prob_hmm))
                biGram_features2.append(bigram_features2(prob_hmm))
                biGram_features3.append(bigram_features3(prob_hmm))
                biGram_features4.append(bigram_features4(prob_hmm))
                biGram_features5.append(bigram_features5(prob_hmm))

# Convert to numpy arrays
hmm = np.array(hmm)
labels = np.array(labels)
num_classes = len(np.unique(labels))
foldlabels = pd.get_dummies(labels).values
sequences = np.array(sequences)
if use_skipgram:
    biGram0 = np.array(biGram_features0)
    biGram1 = np.array(biGram_features1)
    biGram2 = np.array(biGram_features2)
    biGram3 = np.array(biGram_features3)
    biGram4 = np.array(biGram_features4)
    biGram5 = np.array(biGram_features5)
    if clsfeature:
        biGram0 = np.squeeze(biGram0, axis=1) if biGram0.ndim == 3 else biGram0
        biGram1 = np.squeeze(biGram1, axis=1) if biGram1.ndim == 3 else biGram1
        biGram2 = np.squeeze(biGram2, axis=1) if biGram2.ndim == 3 else biGram2
        biGram3 = np.squeeze(biGram3, axis=1) if biGram3.ndim == 3 else biGram3
        biGram4 = np.squeeze(biGram4, axis=1) if biGram4.ndim == 3 else biGram4
        biGram5 = np.squeeze(biGram5, axis=1) if biGram5.ndim == 3 else biGram5
else:
    biGram0 = biGram1 = biGram2 = biGram3 = biGram4 = biGram5 = None

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.print(f"Using device: {device}")

# Start MLflow parent run for training
with mlflow.start_run(run_name="train-val-test") as parent_run:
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
        
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=rs)
        train_val_idx, test_idx = next(splitter.split(sequences, folds))
        
        train_val_labels = np.array(folds)[train_val_idx]
        train_val_seq = np.array(sequences)[train_val_idx]
        splitter_val = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=rs)
        train_idx, val_idx = next(splitter_val.split(train_val_seq, train_val_labels))
        
        train_idx = train_val_idx[train_idx]
        val_idx = train_val_idx[val_idx]
        test_idx = test_idx
        labels_train = labels[train_idx]
        
        esm_dataset = ProteinDataset(sequences, folds, esm_tokenizer, max_length)
        train_dataset_esm = torch.utils.data.Subset(esm_dataset, train_idx)
        val_dataset_esm = torch.utils.data.Subset(esm_dataset, val_idx)
        test_dataset_esm = torch.utils.data.Subset(esm_dataset, test_idx)
        
        train_loader_esm = DataLoader(train_dataset_esm, batch_size=1, shuffle=False)
        val_loader_esm = DataLoader(val_dataset_esm, batch_size=1, shuffle=False)
        test_loader_esm = DataLoader(test_dataset_esm, batch_size=1, shuffle=False)
        
        bigram_tensors_train = [
            torch.tensor(biGram0[train_idx], dtype=torch.float32).to(device),
            torch.tensor(biGram1[train_idx], dtype=torch.float32).to(device),
            torch.tensor(biGram2[train_idx], dtype=torch.float32).to(device),
            torch.tensor(biGram3[train_idx], dtype=torch.float32).to(device),
            torch.tensor(biGram4[train_idx], dtype=torch.float32).to(device),
            torch.tensor(biGram5[train_idx], dtype=torch.float32).to(device)
        ] if use_skipgram else []
        bigram_tensors_val = [
            torch.tensor(biGram0[val_idx], dtype=torch.float32).to(device),
            torch.tensor(biGram1[val_idx], dtype=torch.float32).to(device),
            torch.tensor(biGram2[val_idx], dtype=torch.float32).to(device),
            torch.tensor(biGram3[val_idx], dtype=torch.float32).to(device),
            torch.tensor(biGram4[val_idx], dtype=torch.float32).to(device),
            torch.tensor(biGram5[val_idx], dtype=torch.float32).to(device)
        ] if use_skipgram else []
        bigram_tensors_test = [
            torch.tensor(biGram0[test_idx], dtype=torch.float32).to(device),
            torch.tensor(biGram1[test_idx], dtype=torch.float32).to(device),
            torch.tensor(biGram2[test_idx], dtype=torch.float32).to(device),
            torch.tensor(biGram3[test_idx], dtype=torch.float32).to(device),
            torch.tensor(biGram4[test_idx], dtype=torch.float32).to(device),
            torch.tensor(biGram5[test_idx], dtype=torch.float32).to(device)
        ] if use_skipgram else []
        
        train_dataset_sxg = TensorDataset(
            torch.tensor(hmm[train_idx], dtype=torch.float32).to(device),
            *bigram_tensors_train,
            torch.tensor(foldlabels[train_idx], dtype=torch.float32).to(device)
        )
        val_dataset_sxg = TensorDataset(
            torch.tensor(hmm[val_idx], dtype=torch.float32).to(device),
            *bigram_tensors_val,
            torch.tensor(foldlabels[val_idx], dtype=torch.float32).to(device)
        )
        test_dataset_sxg = TensorDataset(
            torch.tensor(hmm[test_idx], dtype=torch.float32).to(device),
            *bigram_tensors_test,
            torch.tensor(foldlabels[test_idx], dtype=torch.float32).to(device)
        )
        
        train_loader_sxg = DataLoader(train_dataset_sxg, batch_size=1, shuffle=False)
        val_loader_sxg = DataLoader(val_dataset_sxg, batch_size=1, shuffle=False)
        test_loader_sxg = DataLoader(test_dataset_sxg, batch_size=1, shuffle=False)
        
        sxg_checkpoint = f"experiments/{dataset}/SXGbg-Fold/train/{rs}/best_model.pth"
        esm_checkpoint = f"experiments/{dataset}/ESM-2-Small/train/{rs}/best_model.pth"

        bigram_shapes = [bigram_tensor.shape for bigram_tensor in bigram_tensors_train] if use_skipgram else None
        sxg_model = SXGbgFoldModel(num_classes=num_classes, seqlen=seqlen, no_filters1=no_filters1, use_cnn=use_cnn, use_skipgram=use_skipgram, bigram_shapes=bigram_shapes).to(device)
        sxg_state = torch.load(sxg_checkpoint)
        sxg_model.load_state_dict(sxg_state['model_state_dict'])
        sxg_model.eval()

        # Load ESM-2 model for evaluation using AutoModelForSequenceClassification
        esm_model_cls = AutoModelForSequenceClassification.from_pretrained(
            config['esm_checkpoint'],
            num_labels=num_classes
        ).to(device)
        esm_state = torch.load(esm_checkpoint)
        esm_model_cls.load_state_dict(esm_state['state_dict'])
        esm_model_cls.eval()

        # Load ESM-2 model for feature extraction using AutoModel
        esm_model = AutoModel.from_pretrained(
            config['esm_checkpoint'],
            add_pooling_layer=False
        ).to(device)
        state_dict = {k.replace('esm.', ''): v for k, v in esm_state['state_dict'].items() if not k.startswith('classifier')}
        esm_model.load_state_dict(state_dict)
        esm_model.eval()
        
        with mlflow.start_run(run_name=f"random_state-{rs}", nested=True) as rs_run:
            mlflow.set_tag("random_state", rs)
            mlflow.set_tag("run_type", "random_state")
            mlflow.set_tag("dataset", dataset)
            mlflow.set_tag("model", model_name)
            
            # Evaluate ESM-2 model on validation set
            logger.print(f"Evaluating ESM-2 model on validation set for Random State-{rs}...")
            y_true_esm = []
            y_pred_esm = []
            y_pred_proba_esm = []
            esm_val_loss = 0.0
            esm_val_acc = 0.0
            criterion = nn.CrossEntropyLoss()
            
            with torch.no_grad():
                for batch in val_loader_esm:
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    label = batch["label"].to(device)
                    outputs = esm_model_cls(input_ids, attention_mask=attention_mask)
                    logits = outputs.logits
                    loss = criterion(logits, label)
                    esm_val_loss += loss.item()
                    _, predicted = torch.max(logits, 1)
                    y_true_esm.append(label.cpu().numpy())
                    y_pred_esm.append(predicted.cpu().numpy())
                    y_pred_proba_esm.append(torch.softmax(logits, dim=1).cpu().numpy())
            
            esm_val_loss /= len(val_loader_esm)
            y_true_esm = np.concatenate(y_true_esm)
            y_pred_esm = np.concatenate(y_pred_esm)
            y_pred_proba_esm = np.concatenate(y_pred_proba_esm, axis=0)
            
            esm_val_acc = accuracy_score(y_true_esm, y_pred_esm)
            esm_precision = precision_score(y_true_esm, y_pred_esm, average='macro', zero_division=0)
            esm_recall = recall_score(y_true_esm, y_pred_esm, average='macro', zero_division=0)
            esm_f1 = f1_score(y_true_esm, y_pred_esm, average='macro', zero_division=0)
            esm_auroc = roc_auc_score(y_true_esm, y_pred_proba_esm, multi_class='ovr')
            
            esm_val_loss_scaled = round(esm_val_loss * 100, 4)
            esm_val_acc_scaled = round(esm_val_acc * 100, 4)
            esm_precision_scaled = round(esm_precision * 100, 4)
            esm_recall_scaled = round(esm_recall * 100, 4)
            esm_f1_scaled = round(esm_f1 * 100, 4)
            esm_auroc_scaled = round(esm_auroc * 100, 4)
            
            mlflow.log_metric("esm_val_loss", esm_val_loss_scaled)
            mlflow.log_metric("esm_val_accuracy", esm_val_acc_scaled)
            mlflow.log_metric("esm_val_precision", esm_precision_scaled)
            mlflow.log_metric("esm_val_recall", esm_recall_scaled)
            mlflow.log_metric("esm_val_f1_score", esm_f1_scaled)
            mlflow.log_metric("esm_val_auroc", esm_auroc_scaled)
            
            esm_val_results = [{
                'val_loss': esm_val_loss_scaled,
                'val_accuracy': esm_val_acc_scaled,
                'precision': esm_precision_scaled,
                'recall': esm_recall_scaled,
                'f1_score': esm_f1_scaled,
                'auroc': esm_auroc_scaled
            }]
            esm_val_df = pd.DataFrame(esm_val_results)
            esm_val_df.to_csv(f"{train_dir}/{rs}/val/esm_results.csv", index=False)
            mlflow.log_artifact(f"{train_dir}/{rs}/val/esm_results.csv")
            
            logger.print(f"ESM-2 Validation (RS-{rs}): [Loss: {esm_val_loss_scaled:.4f}, Accuracy: {esm_val_acc_scaled:.4f}%, Precision: {esm_precision_scaled:.4f}%, Recall: {esm_recall_scaled:.4f}%, F1: {esm_f1_scaled:.4f}%, AUROC: {esm_auroc_scaled:.4f}%]")
            
            # Evaluate SXGbg-Fold model on validation set
            logger.print(f"Evaluating SXGbg-Fold model on validation set for Random State-{rs}...")
            y_true_sxg = []
            y_pred_sxg = []
            y_pred_proba_sxg = []
            sxg_val_loss = 0.0
            sxg_val_acc = 0.0
            
            with torch.no_grad():
                for batch in val_loader_sxg:
                    hmm_data = batch[0]
                    bigram_data = batch[1:-1] if use_skipgram else []
                    label = torch.argmax(batch[-1], dim=1).to(device)
                    logits = sxg_model(hmm_data, bigram_data)
                    # Log logits shape for debugging
                    logger.print(f"SXGbg-Fold logits shape: {logits.shape}")
                    loss = criterion(logits, label)
                    sxg_val_loss += loss.item()
                    _, predicted = torch.max(logits, 1)
                    y_true_sxg.append(label.cpu().numpy())
                    y_pred_sxg.append(predicted.cpu().numpy())
                    y_pred_proba_sxg.append(torch.softmax(logits, dim=1).cpu().numpy())
            
            sxg_val_loss /= len(val_loader_sxg)
            y_true_sxg = np.concatenate(y_true_sxg)
            y_pred_sxg = np.concatenate(y_pred_sxg)
            y_pred_proba_sxg = np.concatenate(y_pred_proba_sxg, axis=0)
            
            # Log class distribution and shapes
            unique_classes = np.unique(y_true_sxg)
            logger.print(f"SXGbg-Fold validation classes: {unique_classes}, count: {len(unique_classes)}")
            logger.print(f"y_true_sxg shape: {y_true_sxg.shape}, y_pred_proba_sxg shape: {y_pred_proba_sxg.shape}")
            
            sxg_val_acc = accuracy_score(y_true_sxg, y_pred_sxg)
            sxg_precision = precision_score(y_true_sxg, y_pred_sxg, average='macro', zero_division=0)
            sxg_recall = recall_score(y_true_sxg, y_pred_sxg, average='macro', zero_division=0)
            sxg_f1 = f1_score(y_true_sxg, y_pred_sxg, average='macro', zero_division=0)
            
            # Compute AUROC only if all classes are present
            sxg_auroc = 0.0
            if len(unique_classes) == num_classes:
                sxg_auroc = roc_auc_score(y_true_sxg, y_pred_proba_sxg, multi_class='ovr')
            else:
                logger.print(f"Skipping AUROC for RS-{rs}: Validation set has {len(unique_classes)} classes, expected {num_classes}")
            
            sxg_val_loss_scaled = round(sxg_val_loss * 100, 4)
            sxg_val_acc_scaled = round(sxg_val_acc * 100, 4)
            sxg_precision_scaled = round(sxg_precision * 100, 4)
            sxg_recall_scaled = round(sxg_recall * 100, 4)
            sxg_f1_scaled = round(sxg_f1 * 100, 4)
            sxg_auroc_scaled = round(sxg_auroc * 100, 4)
            
            mlflow.log_metric("sxg_val_loss", sxg_val_loss_scaled)
            mlflow.log_metric("sxg_val_accuracy", sxg_val_acc_scaled)
            mlflow.log_metric("sxg_val_precision", sxg_precision_scaled)
            mlflow.log_metric("sxg_val_recall", sxg_recall_scaled)
            mlflow.log_metric("sxg_val_f1_score", sxg_f1_scaled)
            mlflow.log_metric("sxg_val_auroc", sxg_auroc_scaled)
            
            sxg_val_results = [{
                'val_loss': sxg_val_loss_scaled,
                'val_accuracy': sxg_val_acc_scaled,
                'precision': sxg_precision_scaled,
                'recall': sxg_recall_scaled,
                'f1_score': sxg_f1_scaled,
                'auroc': sxg_auroc_scaled
            }]
            sxg_val_df = pd.DataFrame(sxg_val_results)
            sxg_val_df.to_csv(f"{train_dir}/{rs}/val/sxg_results.csv", index=False)
            mlflow.log_artifact(f"{train_dir}/{rs}/val/sxg_results.csv")
            
            logger.print(f"SXGbg-Fold Validation (RS-{rs}): [Loss: {sxg_val_loss_scaled:.4f}, Accuracy: {sxg_val_acc_scaled:.4f}%, Precision: {sxg_precision_scaled:.4f}%, Recall: {sxg_recall_scaled:.4f}%, F1: {sxg_f1_scaled:.4f}%, AUROC: {sxg_auroc_scaled:.4f}%]")
            
            # Extract ESM-2 features using AutoModel
            train_esm_features = []
            val_esm_features = []
            test_esm_features = []
            with torch.no_grad():
                for batch in train_loader_esm:
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    esm_outputs = esm_model(input_ids, attention_mask=attention_mask)
                    esm_features = esm_outputs.last_hidden_state[:, 0, :]
                    train_esm_features.append(esm_features.cpu().numpy())
                
                for batch in val_loader_esm:
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    esm_outputs = esm_model(input_ids, attention_mask=attention_mask)
                    esm_features = esm_outputs.last_hidden_state[:, 0, :]
                    val_esm_features.append(esm_features.cpu().numpy())
                
                for batch in test_loader_esm:
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    esm_outputs = esm_model(input_ids, attention_mask=attention_mask)
                    esm_features = esm_outputs.last_hidden_state[:, 0, :]
                    test_esm_features.append(esm_features.cpu().numpy())
            
            train_esm_features = np.concatenate(train_esm_features, axis=0)
            val_esm_features = np.concatenate(val_esm_features, axis=0)
            test_esm_features = np.concatenate(test_esm_features, axis=0)

            # Extract SXGbg features
            train_sxg_features = []
            val_sxg_features = []
            test_sxg_features = []
            with torch.no_grad():
                for batch in train_loader_sxg:
                    hmm_data = batch[0]
                    bigram_data = batch[1:-1] if use_skipgram else []
                    outputs = sxg_model(hmm_data, bigram_data, return_features=True)
                    train_sxg_features.append(outputs.cpu().numpy())
                
                for batch in val_loader_sxg:
                    hmm_data = batch[0]
                    bigram_data = batch[1:-1] if use_skipgram else []
                    outputs = sxg_model(hmm_data, bigram_data, return_features=True)
                    val_sxg_features.append(outputs.cpu().numpy())
                
                for batch in test_loader_sxg:
                    hmm_data = batch[0]
                    bigram_data = batch[1:-1] if use_skipgram else []
                    outputs = sxg_model(hmm_data, bigram_data, return_features=True)
                    test_sxg_features.append(outputs.cpu().numpy())
            
            train_sxg_features = np.concatenate(train_sxg_features, axis=0)
            val_sxg_features = np.concatenate(val_sxg_features, axis=0)
            test_sxg_features = np.concatenate(test_sxg_features, axis=0)

            # Combine ESM-2 and SXGbg features
            train_combined_features = np.concatenate([train_esm_features, train_sxg_features], axis=1)
            val_combined_features = np.concatenate([val_esm_features, val_sxg_features], axis=1)
            test_combined_features = np.concatenate([test_esm_features, test_sxg_features], axis=1)

            # Create TensorDatasets for combined features
            train_dataset = TensorDataset(
                torch.tensor(train_combined_features, dtype=torch.float32).to(device),
                torch.tensor(foldlabels[train_idx], dtype=torch.float32).to(device)
            )
            val_dataset = TensorDataset(
                torch.tensor(val_combined_features, dtype=torch.float32).to(device),
                torch.tensor(foldlabels[val_idx], dtype=torch.float32).to(device)
            )
            test_dataset = TensorDataset(
                torch.tensor(test_combined_features, dtype=torch.float32).to(device),
                torch.tensor(foldlabels[test_idx], dtype=torch.float32).to(device)
            )

            # Create DataLoaders for combined features
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
            test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
            
            class_counts = Counter(labels_train)
            class_weights = {i: len(labels_train) / (num_classes * count) for i, count in class_counts.items()}
            weights = np.array([class_weights.get(i, 1.0) for i in range(num_classes)])
            weights = weights / weights.sum() * num_classes
            class_weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)

            # Initialize SimpleDNN model
            input_dim = train_combined_features.shape[1]
            dnn_model = SimpleDNN(input_dim=input_dim, num_classes=num_classes).to(device)
            criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
            optimizer = Adam(dnn_model.parameters(), lr=learning_rate, weight_decay=weight_decay)
            early_stopper = EarlyStopper(patience=patience, min_delta=min_delta)
            load_file = f"{train_dir}/{rs}/best_dnn_model.pth"

            # Training loop
            train_losses = []
            val_losses = []
            for epoch in range(max_epochs):
                epoch_train_loss = 0.0
                epoch_train_acc = 0.0
                dnn_model.train()
                for features, labels in train_loader:
                    optimizer.zero_grad()
                    outputs = dnn_model(features)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                    epoch_train_loss += loss.item()
                    _, predicted = torch.max(outputs, 1)
                    label_indices = torch.argmax(labels, dim=1)
                    acc = accuracy_score(label_indices.cpu().numpy(), predicted.cpu().numpy())
                    epoch_train_acc += acc
                
                epoch_train_loss /= len(train_loader)
                epoch_train_acc /= len(train_loader)
                train_losses.append(epoch_train_loss)
                
                dnn_model.eval()
                epoch_val_loss = 0.0
                epoch_val_acc = 0.0
                y_true = []
                y_pred = []
                y_pred_proba = []
                with torch.no_grad():
                    for features, labels in val_loader:
                        outputs = dnn_model(features)
                        loss = criterion(outputs, labels)
                        epoch_val_loss += loss.item()
                        _, predicted = torch.max(outputs, 1)
                        label_indices = torch.argmax(labels, dim=1)
                        acc = accuracy_score(label_indices.cpu().numpy(), predicted.cpu().numpy())
                        epoch_val_acc += acc
                        y_true.append(label_indices.cpu().numpy())
                        y_pred.append(predicted.cpu().numpy())
                        y_pred_proba.append(torch.softmax(outputs, dim=1).cpu().numpy())
                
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
            
            plot_loss_curves(train_losses, val_losses, f"{train_dir}/{rs}/val/figures/loss_curve.png")
            mlflow.log_artifact(f"{train_dir}/{rs}/val/figures/loss_curve.png")
            
            state = torch.load(load_file)
            dnn_model.load_state_dict(state['state_dict'])
            dnn_model.eval()
            
            y_true_val = []
            y_pred_val = []
            y_pred_proba_val = []
            val_loss = 0.0
            val_acc = 0.0
            with torch.no_grad():
                for features, labels in val_loader:
                    outputs = dnn_model(features)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs, 1)
                    label_indices = torch.argmax(labels, dim=1)
                    acc = accuracy_score(label_indices.cpu().numpy(), predicted.cpu().numpy())
                    val_acc += acc
                    y_true_val.append(label_indices.cpu().numpy())
                    y_pred_val.append(predicted.cpu().numpy())
                    y_pred_proba_val.append(torch.softmax(outputs, dim=1).cpu().numpy())
            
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
            
            y_true_test = []
            y_pred_test = []
            y_pred_proba_test = []
            test_loss = 0.0
            test_acc = 0.0
            with torch.no_grad():
                for features, labels in test_loader:
                    outputs = dnn_model(features)
                    loss = criterion(outputs, labels)
                    test_loss += loss.item()
                    _, predicted = torch.max(outputs, 1)
                    label_indices = torch.argmax(labels, dim=1)
                    acc = accuracy_score(label_indices.cpu().numpy(), predicted.cpu().numpy())
                    test_acc += acc
                    y_true_test.append(label_indices.cpu().numpy())
                    y_pred_test.append(predicted.cpu().numpy())
                    y_pred_proba_test.append(torch.softmax(outputs, dim=1).cpu().numpy())
            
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

resdata = f"5-random-state accuracy of Protein Fold Prediction using ESMxSXGbg is: {round(np.mean(acc_test_rs), 4)}%\n"
logger.print(resdata)
logger.print(f"5 Random State Validation Accuracies:", acc_val_rs)
logger.print(f"5 Random State Test Accuracies:", acc_test_rs)
logger.print(f"Epochs per Random State:", epochs_per_rs)
logger.print(f"Average Epochs:", int(np.mean(epochs_per_rs)))