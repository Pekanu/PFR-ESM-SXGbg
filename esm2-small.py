import argparse
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, accuracy_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import Adam
from tqdm import tqdm
import yaml
import mlflow
import subprocess
from collections import Counter
from helper import plot_roc_curve, plot_confusion_matrix, plot_loss_curves, set_seeds, EarlyStopper, save_model, Logger, ProteinDataset, SPLITS_PATH

from warnings import filterwarnings

filterwarnings("ignore")

# Argument parser
parser = argparse.ArgumentParser(description='Protein Fold Recognition with ESM-2')
parser.add_argument('--dataset', type=str, choices=['scope', 'dd', 'edd', 'tg'], default='scope', help='Dataset to use')
parser.add_argument('--config', type=str, default=None, help='Path to config.yaml')
args = parser.parse_args()
dataset = args.dataset

# Set seeds for reproducibility
set_seeds(0)

# Default configuration
default_config = {
    'dataset': dataset,
    'model': 'ESM-2-Small',
    'model_checkpoint': 'facebook/esm2_t6_8M_UR50D',
    'learning_rate': 5e-5,
    'batch_size': 8,
    'max_epochs': 100,
    'patience': 5,
    'min_delta': 0,
    'n_splits': 5,
    'max_length': 512,
    'freeze_backbone': False,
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
model_checkpoint = config['model_checkpoint']
learning_rate = config['learning_rate']
batch_size = config['batch_size']
max_epochs = config['max_epochs']
patience = config['patience']
min_delta = config['min_delta']
n_splits = config['n_splits']
max_length = config['max_length']
freeze_backbone = config['freeze_backbone']

# MLflow setup
experiment_name = f"{dataset}-ESM-2-Small"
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
splits_df = pd.read_csv(f"{SPLITS_PATH}/{dataset}_splits.csv")
sequences = splits_df["sequence"].tolist()
encoder = LabelEncoder()
folds = encoder.fit_transform(splits_df["label"]).tolist()

logger.print(f"Number of sequences: {len(sequences)}")
logger.print(f"Maximum sequence length: {len(max(sequences, key=len))}")
logger.print(f"Number of folds: {len(set(folds))}")

# Initialize tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, do_lower_case=False)

# Initialize dataset
ds = ProteinDataset(sequences, folds, tokenizer, max_length)

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.print(f"Using device: {device}")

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
        
        # Reload model to reset weights
        num_classes = len(set(folds))
        model = AutoModelForSequenceClassification.from_pretrained(
            model_checkpoint,
            num_labels=num_classes,
            ignore_mismatched_sizes=True
        )
        model.to(device)

        # Freeze backbone if specified
        if freeze_backbone:
            logger.print("Freezing ESM-2 backbone layers (except classifier head)...")
            for name, param in model.named_parameters():
                if "classifier" not in name:
                    param.requires_grad = False
        else:
            logger.print("Training all layers (backbone and classifier head).")

        # Start MLflow child run for random state
        with mlflow.start_run(run_name=f"random_state-{rs}", nested=True) as rs_run:
            mlflow.set_tag("random_state", rs)
            mlflow.set_tag("run_type", "random_state")
            mlflow.set_tag("dataset", dataset)
            mlflow.set_tag("model", model_name)
            
            # Get indices from splits CSV
            split_col = f'rs_{rs}'
            train_idx = np.where(splits_df[split_col] == 'train')[0]
            val_idx = np.where(splits_df[split_col] == 'val')[0]
            test_idx = np.where(splits_df[split_col] == 'test')[0]
            labels_train = np.array(folds)[train_idx]
            
            class_counts = Counter(labels_train)
            class_weights = {i: len(labels_train) / (num_classes * count) for i, count in class_counts.items()}
            weights = np.array([class_weights.get(i, 1.0) for i in range(num_classes)])
            weights = weights / weights.sum() * num_classes
            class_weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)
            
            # Prepare datasets
            train_dataset = torch.utils.data.Subset(ds, train_idx)
            val_dataset = torch.utils.data.Subset(ds, val_idx)
            test_dataset = torch.utils.data.Subset(ds, test_idx)
            
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True)
            val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=8, pin_memory=True)
            test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=8, pin_memory=True)
            
            # Optimizer
            optimizer = Adam(model.parameters(), lr=learning_rate)
            
            # Loss
            criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
            
            # Early stopping
            early_stopper = EarlyStopper(patience=patience, min_delta=min_delta)
            load_file = f"{train_dir}/{rs}/best_model.pth"
            train_losses = []
            val_losses = []
            epochs_trained = 0
            
            # Training loop
            for epoch in tqdm(range(max_epochs), desc=f"Random State-{rs}"):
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
                    
                    epoch_train_loss += loss.item()
                    _, predicted = torch.max(logits, 1)
                    acc = accuracy_score(labels.cpu().numpy(), predicted.cpu().numpy())
                    epoch_train_acc += acc
                
                epoch_train_loss /= len(train_loader)
                epoch_train_acc /= len(train_loader)
                train_losses.append(epoch_train_loss)
                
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
                        _, predicted = torch.max(logits, 1)
                        acc = accuracy_score(labels.cpu().numpy(), predicted.cpu().numpy())
                        epoch_val_acc += acc
                        y_true.append(labels.cpu().numpy())
                        y_pred.append(torch.argmax(logits, dim=1).cpu().numpy())
                        y_pred_proba.append(torch.softmax(logits, dim=1).cpu().numpy())
                
                epoch_val_loss /= len(val_loader)
                epoch_val_acc /= len(val_loader)
                val_losses.append(epoch_val_loss)
                
                # Print train and validation metrics using logger
                logger.print(f"Epoch {epoch+1}/{max_epochs} - Train Loss: {epoch_train_loss:.4f}, Train Accuracy: {epoch_train_acc:.4f}, Val Loss: {epoch_val_loss:.4f}, Val Accuracy: {epoch_val_acc:.4f}")
                
                # Early stopping
                if not early_stopper.early_stop(epoch_val_loss):
                    save_model(model, optimizer, load_file)
                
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
            
            # Evaluate best model
            state = torch.load(load_file)
            model.load_state_dict(state['state_dict'])
            model.eval()
            y_true_val = []
            y_pred_val = []
            y_pred_proba_val = []
            val_loss = 0.0
            val_acc = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels = batch["label"].to(device)
                    
                    outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss
                    logits = outputs.logits
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(logits, 1)
                    acc = accuracy_score(labels.cpu().numpy(), predicted.cpu().numpy())
                    val_acc += acc
                    y_true_val.append(labels.cpu().numpy())
                    y_pred_val.append(torch.argmax(logits, dim=1).cpu().numpy())
                    y_pred_proba_val.append(torch.softmax(logits, dim=1).cpu().numpy())
            
            val_loss /= len(val_loader)
            val_acc /= len(val_loader)
            y_true_val = np.concatenate(y_true_val)
            y_pred_val = np.concatenate(y_pred_val)
            y_pred_proba_val = np.concatenate(y_pred_proba_val, axis=0)
            
            # Compute validation metrics
            precision_val = precision_score(y_true_val, y_pred_val, average='macro', zero_division=0)
            recall_val = recall_score(y_true_val, y_pred_val, average='macro', zero_division=0)
            f1_val = f1_score(y_true_val, y_pred_val, average='macro', zero_division=0)
            auroc_val = roc_auc_score(y_true_val, y_pred_proba_val, multi_class='ovr')
            
            # Log validation metrics (scaled by 100 and rounded to 4 digits)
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
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels = batch["label"].to(device)
                    
                    outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss
                    logits = outputs.logits
                    
                    test_loss += loss.item()
                    _, predicted = torch.max(logits, 1)
                    acc = accuracy_score(labels.cpu().numpy(), predicted.cpu().numpy())
                    test_acc += acc
                    y_true_test.append(labels.cpu().numpy())
                    y_pred_test.append(torch.argmax(logits, dim=1).cpu().numpy())
                    y_pred_proba_test.append(torch.softmax(logits, dim=1).cpu().numpy())
            
            test_loss /= len(test_loader)
            test_acc /= len(test_loader)
            y_true_test = np.concatenate(y_true_test)
            y_pred_test = np.concatenate(y_pred_test)
            y_pred_proba_test = np.concatenate(y_pred_proba_test, axis=0)
            
            # Compute test metrics
            precision_test = precision_score(y_true_test, y_pred_test, average='macro', zero_division=0)
            recall_test = recall_score(y_true_test, y_pred_test, average='macro', zero_division=0)
            f1_test = f1_score(y_true_test, y_pred_test, average='macro', zero_division=0)
            auroc_test = roc_auc_score(y_true_test, y_pred_proba_test, multi_class='ovr')
            
            # Log test metrics (scaled by 100 and rounded to 4 digits)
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
    
    # Save and log random state results
    rs_df = pd.DataFrame(rs_results)
    rs_df.to_csv(f"{train_dir}/results.csv", index=False)
    mlflow.log_artifact(f"{train_dir}/results.csv")
    
    mlflow.log_metric("mean_val_accuracy", round(np.mean(acc_val_rs), 4))
    mlflow.log_metric("mean_test_accuracy", round(np.mean(acc_test_rs), 4))
    mlflow.log_metric("mean_epochs_trained", round(np.mean(epochs_per_rs), 4))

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

resdata = f"5-random-state accuracy of Protein Fold Prediction using ESM-2 is: {round(np.mean(acc_test_rs), 4)}%\n"
logger.print(resdata)
logger.print(f"5 Random State Validation Accuracies:", acc_val_rs)
logger.print(f"5 Random State Test Accuracies:", acc_test_rs)
logger.print(f"Epochs per Random State:", epochs_per_rs)
logger.print(f"Average Epochs:", int(np.mean(epochs_per_rs)))