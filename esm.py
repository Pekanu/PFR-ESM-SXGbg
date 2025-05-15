import argparse
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW
from torchmetrics import Accuracy
from tqdm import tqdm
import yaml
import mlflow
import subprocess
from collections import Counter
from helper import plot_roc_curve, plot_confusion_matrix, plot_loss_curves, set_seeds, EarlyStopper, save_model, Logger
from warnings import filterwarnings

filterwarnings("ignore")

# Argument parser
parser = argparse.ArgumentParser(description='Protein Fold Recognition with ESM-2')
parser.add_argument('--dataset', type=str, choices=['SCOPe', 'DD', 'EDD', 'TG'], default='SCOPe', help='Dataset to use')
parser.add_argument('--config', type=str, default=None, help='Path to config.yaml')
args = parser.parse_args()
dataset = args.dataset

# Set seeds for reproducibility (same as SXGbg-Fold)
set_seeds(0)

# Default configuration
default_config = {
    'dataset': dataset,
    'model': 'ESM-2',
    'model_checkpoint': 'facebook/esm2_t30_150M_UR50D',
    'data_path': {
        'SCOPe': './astral_2_08_final.csv',
        'DD': './data/dd_Fold_labels.txt',
        'EDD': './data/edd_Fold_labels.txt',
        'TG': './data/tg_Fold_labels.txt'
    },
    'freeze_esm': True,
    'learning_rate': 2e-5,
    'batch_size': 4,
    'max_epochs': 100,
    'patience': 5,
    'n_splits': 5,
    'weight_decay': 0.01,
    'max_length': 512
}

# Directory setup
base_dir = 'experiments'
model_name = default_config['model']
exp_dir = os.path.join(base_dir, dataset, model_name)
train_dir = os.path.join(exp_dir, 'train')
test_dir = os.path.join(exp_dir, 'test')

# Create directories
os.makedirs(train_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)
for fold in range(1, default_config['n_splits'] + 1):
    fold_dir = os.path.join(train_dir, str(fold), 'figures')
    checkpoint_dir = os.path.join(train_dir, str(fold), 'checkpoints')
    os.makedirs(fold_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(os.path.join(test_dir, 'figures'), exist_ok=True)

# Initialize logger
log_file = os.path.join(exp_dir, 'output.txt')
logger = Logger(log_file)

# Load or create config.yaml
config_path = args.config if args.config else os.path.join(exp_dir, 'config.yaml')
if os.path.exists(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    logger.print(f"Loaded parameters from existing {config_path}")
else:
    config = default_config
    with open(config_path, 'w') as f:
        yaml.dump(config, f)
    logger.print(f"Created new {config_path} with default parameters")

# Override dataset if specified via argument
config['dataset'] = dataset

# Extract parameters
data_path = config['data_path'][dataset]
model_checkpoint = config['model_checkpoint']
freeze_esm = config['freeze_esm']
learning_rate = config['learning_rate']
batch_size = config['batch_size']
max_epochs = config['max_epochs']
patience = config['patience']
n_splits = config['n_splits']
weight_decay = config['weight_decay']
max_length = config['max_length']

# MLflow setup
mlflow.set_tracking_uri("./")
experiment_name = f"{dataset}-ESM-2"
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
if dataset == "SCOPe":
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

# Initialize tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, do_lower_case=False)

# Protein dataset
class ProteinDataset(Dataset):
    def __init__(self, sequences, labels, tokenizer, max_length):
        self.sequences = sequences
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence = self.sequences[idx]
        label = self.labels[idx]
        encoding = self.tokenizer.encode_plus(
            sequence,
            add_special_tokens=True,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long)
        }

# Initialize dataset
ds = ProteinDataset(sequences, folds, tokenizer, max_length)

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.print(f"Using device: {device}")

# Initial train-test split
splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(sequences, folds))

# Prepare train and test sets
sequences_train_full = np.array(sequences)[train_idx]
folds_train_full = np.array(folds)[train_idx]
sequences_test = np.array(sequences)[test_idx]
folds_test = np.array(folds)[test_idx]

# Compute class weights for full training set
num_classes = len(set(folds))
class_counts = Counter(folds_train_full)
class_weights = {i: len(folds_train_full) / (num_classes * count) for i, count in class_counts.items()}
weights = np.array([class_weights.get(i, 1.0) for i in range(num_classes)])
weights = weights / weights.sum() * num_classes
class_weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)

# Cross-validation setup
kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
fold_results = []
epochs_per_fold = []

# Start MLflow parent run for training
with mlflow.start_run(run_name="train") as parent_train_run:
    # Log parameters
    for key, value in config.items():
        if key != 'data_path':
            mlflow.log_param(key, value)
    mlflow.set_tag("run_type", "parent_train")
    mlflow.set_tag("dataset", dataset)
    mlflow.set_tag("model", model_name)

    for fold, (train, val) in enumerate(kf.split(sequences_train_full, folds_train_full), 1):
        logger.print(f"Training Fold-{fold}...")
        
        # Start MLflow child run for fold
        with mlflow.start_run(run_name=f"fold-{fold}", nested=True) as fold_run:
            mlflow.set_tag("fold", fold)
            mlflow.set_tag("run_type", "fold")
            mlflow.set_tag("dataset", dataset)
            mlflow.set_tag("model", model_name)
            
            # Prepare fold data
            train_sampler = torch.utils.data.SubsetRandomSampler(train)
            val_sampler = torch.utils.data.SubsetRandomSampler(val)
            train_loader = DataLoader(ds, batch_size=batch_size, sampler=train_sampler)
            val_loader = DataLoader(ds, batch_size=1, sampler=val_sampler)
            
            # Compute class weights for this fold
            fold_class_counts = Counter(folds_train_full[train])
            fold_class_weights = {i: len(folds_train_full[train]) / (num_classes * count) for i, count in fold_class_counts.items()}
            fold_weights = np.array([fold_class_weights.get(i, 1.0) for i in range(num_classes)])
            fold_weights = fold_weights / fold_weights.sum() * num_classes
            fold_class_weights_tensor = torch.tensor(fold_weights, dtype=torch.float32).to(device)
            
            # Initialize model
            model = AutoModelForSequenceClassification.from_pretrained(
                model_checkpoint,
                num_labels=num_classes,
                ignore_mismatched_sizes=True
            )
            if freeze_esm:
                for name, param in model.named_parameters():
                    if "classifier" not in name:
                        param.requires_grad = False
            model.to(device)
            
            # Optimizer and scheduler
            optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate, weight_decay=weight_decay)
            total_steps = len(train_loader) * max_epochs
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=0,
                num_training_steps=total_steps
            )
            
            # Loss and metricsMotif metrics
            criterion = nn.CrossEntropyLoss(weight=fold_class_weights_tensor)
            accuracy_metric = Accuracy(task="multiclass", num_classes=num_classes).to(device)
            
            # Early stopping
            early_stopper = EarlyStopper(patience=patience, min_delta=0.001)
            load_file = f"{train_dir}/{fold}/checkpoints/best_model.pth"
            train_losses = []
            val_losses = []
            
            for epoch in tqdm(range(max_epochs), desc=f"Fold-{fold}"):
                # Training
                model.train()
                epoch_train_loss = 0.0
                epoch_train_acc = 0.0
                for batch in train_loader:
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels = batch["label"].to(device)
                    
                    optimizer.zero_grad()
                    outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss
                    logits = outputs.logits
                    
                    loss.backward()
                    optimizer.step()
                    scheduler.step()
                    
                    epoch_train_loss += loss.item()
                    acc = accuracy_metric(logits, labels)
                    epoch_train_acc += acc.item()
                
                epoch_train_loss /= len(train_loader)
                epoch_train_acc /= len(train_loader)
                train_losses.append(epoch_train_loss)
                mlflow.log_metric("train_loss", epoch_train_loss, step=epoch)
                mlflow.log_metric("train_accuracy", epoch_train_acc, step=epoch)
                
                # Validation
                model.eval()
                epoch_val_loss = 0.0
                epoch_val_acc = 0.0
                y_true = []
                y_pred = []
                y_pred_proba = []
                with torch.no_grad():
                    for batch in val_loader:
                        input_ids = batch["input_ids"].to(device)
                        attention_mask = batch["attention_mask"].to(device)
                        labels = batch["label"].to(device)
                        
                        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                        loss = outputs.loss
                        logits = outputs.logits
                        
                        epoch_val_loss += loss.item()
                        acc = accuracy_metric(logits, labels)
                        epoch_val_acc += acc.item()
                        y_true.append(labels.cpu().numpy())
                        y_pred.append(torch.argmax(logits, dim=1).cpu().numpy())
                        y_pred_proba.append(torch.softmax(logits, dim=1).cpu().numpy())
                
                epoch_val_loss /= len(val_loader)
                epoch_val_acc /= len(val_loader)
                val_losses.append(epoch_val_loss)
                mlflow.log_metric("val_loss", epoch_val_loss, step=epoch)
                mlflow.log_metric("val_accuracy", epoch_val_acc, step=epoch)
                
                # Early stopping
                if not early_stopper.early_stop(epoch_val_loss):
                    # save_model(model, optimizer, load_file)
                    pass
                
                if early_stopper.early_stop(epoch_val_loss):
                    logger.print(f"Early stopping at epoch {epoch+1}")
                    epochs_per_fold.append(epoch + 1)
                    break
            else:
                epochs_per_fold.append(max_epochs)
            
            # Plot and log loss curves
            plot_loss_curves(train_losses, val_losses, f"{train_dir}/{fold}/figures/loss_curve.png")
            mlflow.log_artifact(f"{train_dir}/{fold}/figures/loss_curve.png")
            
            # Evaluate best model
            # state = torch.load(load_file)
            # model.load_state_dict(state['state_dict'])
            model.eval()
            y_true = []
            y_pred = []
            y_pred_proba = []
            val_loss = 0.0
            val_acc = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels = batch["label"].to(device)
                    
                    outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss
                    torch.cuda.empty_cache()
                    logits = outputs.logits
                    
                    val_loss += loss.item()
                    acc = accuracy_metric(logits, labels)
                    val_acc += acc.item()
                    y_true.append(labels.cpu().numpy())
                    y_pred.append(torch.argmax(logits, dim=1).cpu().numpy())
                    y_pred_proba.append(torch.softmax(logits, dim=1).cpu().numpy())
            
            val_loss /= len(val_loader)
            val_acc /= len(val_loader)
            y_true = np.concatenate(y_true)
            y_pred = np.concatenate(y_pred)
            y_pred_proba = np.concatenate(y_pred_proba, axis=0)
            
            # Compute metrics
            precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
            recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
            f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
            auroc = roc_auc_score(y_true, y_pred_proba, multi_class='ovr')
            
            # Log metrics
            mlflow.log_metric("final_val_loss", val_loss)
            mlflow.log_metric("final_val_accuracy", val_acc)
            mlflow.log_metric("precision", precision)
            mlflow.log_metric("recall", recall)
            mlflow.log_metric("f1_score", f1)
            mlflow.log_metric("auroc", auroc)
            mlflow.log_metric("epochs_trained", epochs_per_fold[-1])
            
            fold_results.append({
                'fold': fold,
                'val_loss': val_loss,
                'val_accuracy': val_acc,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'auroc': auroc,
                'epochs_trained': epochs_per_fold[-1]
            })
            
            # Plot and log ROC and confusion matrix
            plot_roc_curve(y_true, y_pred_proba, num_classes, f"{train_dir}/{fold}/figures/roc_curve.png")
            plot_confusion_matrix(y_true, y_pred, num_classes, f"{train_dir}/{fold}/figures/confusion_matrix.png")
            mlflow.log_artifact(f"{train_dir}/{fold}/figures/roc_curve.png")
            mlflow.log_artifact(f"{train_dir}/{fold}/figures/confusion_matrix.png")
            
            logger.print(f"Fold-{fold} : [Loss: {val_loss:.4f}, Accuracy: {val_acc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, AUROC: {auroc:.4f}]")
            logger.print(f"pred_scores shape = {y_pred_proba.shape}")
    
    # Save and log fold results to CSV
    fold_df = pd.DataFrame(fold_results)
    fold_df.to_csv(f"{train_dir}/results.csv", index=False)
    mlflow.log_artifact(f"{train_dir}/results.csv")
    
    # Log average metrics to parent run
    mlflow.log_metric("mean_val_accuracy", np.mean([r['val_accuracy'] for r in fold_results]))
    mlflow.log_metric("mean_epochs_trained", np.mean(epochs_per_fold))

# Final training on full training set
logger.print("Training final model on full training set...")
avg_epochs = int(np.mean(epochs_per_fold))

train_dataset = ProteinDataset(sequences_train_full, folds_train_full, tokenizer, max_length)
test_dataset = ProteinDataset(sequences_test, folds_test, tokenizer, max_length)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

# Start MLflow run for test
with mlflow.start_run(run_name="test") as test_run:
    # Log parameters
    for key, value in config.items():
        if key != 'data_path':
            mlflow.log_param(key, value)
    mlflow.set_tag("run_type", "test")
    mlflow.set_tag("dataset", dataset)
    mlflow.set_tag("model", model_name)
    
    # Initialize final model
    final_model = AutoModelForSequenceClassification.from_pretrained(
        model_checkpoint,
        num_labels=num_classes,
        ignore_mismatched_sizes=True
    )
    if freeze_esm:
        for name, param in final_model.named_parameters():
            if "classifier" not in name:
                param.requires_grad = False
    final_model.to(device)
    
    # Optimizer and scheduler
    optimizer = AdamW([p for p in final_model.parameters() if p.requires_grad], lr=learning_rate, weight_decay=weight_decay)
    total_steps = len(train_loader) * avg_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps
    )
    
    # Training
    final_model.train()
    train_losses = []
    for epoch in tqdm(range(avg_epochs), desc="Final Training"):
        epoch_train_loss = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            
            optimizer.zero_grad()
            outputs = final_model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            epoch_train_loss += loss.item()
        
        epoch_train_loss /= len(train_loader)
        train_losses.append(epoch_train_loss)
        mlflow.log_metric("train_loss", epoch_train_loss, step=epoch)
    
    # Plot and log loss curves (no validation loss for final training)
    plot_loss_curves(train_losses, None, f"{test_dir}/figures/loss_curve.png")
    mlflow.log_artifact(f"{test_dir}/figures/loss_curve.png")
    
    # Evaluate on test set
    final_model.eval()
    test_loss = 0.0
    test_acc = 0.0
    y_true = []
    y_pred = []
    y_pred_proba = []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            
            outputs = final_model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            torch.cuda.empty_cache()
            logits = outputs.logits
            
            test_loss += loss.item()
            acc = accuracy_metric(logits, labels)
            test_acc += acc.item()
            y_true.append(labels.cpu().numpy())
            y_pred.append(torch.argmax(logits, dim=1).cpu().numpy())
            y_pred_proba.append(torch.softmax(logits, dim=1).cpu().numpy())
    
    test_loss /= len(test_loader)
    test_acc /= len(test_loader)
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    y_pred_proba = np.concatenate(y_pred_proba, axis=0)
    
    # Compute test metrics
    precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    auroc = roc_auc_score(y_true, y_pred_proba, multi_class='ovr')
    
    # Log metrics
    mlflow.log_metric("test_loss", test_loss)
    mlflow.log_metric("test_accuracy", test_acc)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)
    mlflow.log_metric("auroc", auroc)
    
    # Save and log test results to CSV
    test_results = [{
        'test_loss': test_loss,
        'test_accuracy': test_acc,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'auroc': auroc
    }]
    test_df = pd.DataFrame(test_results)
    test_df.to_csv(f"{test_dir}/results.csv", index=False)
    mlflow.log_artifact(f"{test_dir}/results.csv")
    
    # Plot and log ROC and confusion matrix for test set
    plot_roc_curve(y_true, y_pred_proba, num_classes, f"{test_dir}/figures/roc_curve.png")
    plot_confusion_matrix(y_true, y_pred, num_classes, f"{test_dir}/figures/confusion_matrix.png")
    mlflow.log_artifact(f"{test_dir}/figures/roc_curve.png")
    mlflow.log_artifact(f"{test_dir}/figures/confusion_matrix.png")
    
    logger.print(f"Final Test Results: [Loss: {test_loss:.4f}, Accuracy: {test_acc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, AUROC: {auroc:.4f}]")
    logger.print(f"Final pred_scores shape = {y_pred_proba.shape}")
    logger.print("# of Labels:", num_classes)