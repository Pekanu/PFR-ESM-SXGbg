import os
import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import yaml
import argparse
from collections import Counter
import mlflow
import subprocess
import parse_files as p
from features import bigram_features0, bigram_features1, bigram_features2, bigram_features3, bigram_features4, bigram_features5
from helper import plot_roc_curve, plot_confusion_matrix, plot_loss_curves, set_seeds, Logger

# Argument parser
parser = argparse.ArgumentParser(description='Protein Fold Recognition with Attention Model')
parser.add_argument('--dataset', type=str, choices=['SCOPe', 'DD', 'EDD', 'TG'], default='SCOPe', help='Dataset to use')
args = parser.parse_args()
dataset = args.dataset

# Set random seeds for reproducibility
set_seeds(0)

# Default configuration
default_config = {
    'dataset': dataset,
    'model': 'Attention',
    'clsfeature': False,
    'rawdata': 'hmm',
    'predtype': 'Fold',
    'seqlen': 200,
    'no_filters1': 4,
    'learning_rate': 0.001,
    'batch_size': 64,
    'patience': 50,
    'max_epochs': 500,
    'weight_decay': 0.01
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
for fold in range(1, 11):
    fold_dir = os.path.join(train_dir, str(fold), 'figures')
    os.makedirs(fold_dir, exist_ok=True)
os.makedirs(os.path.join(test_dir, 'figures'), exist_ok=True)

# Initialize logger
log_file = os.path.join(exp_dir, 'output.txt')
logger = Logger(log_file)

# Check for existing config.yaml or create new one
config_path = os.path.join(exp_dir, 'config.yaml')
if os.path.exists(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    logger.print(f"Loaded parameters from existing {config_path}")
else:
    config = default_config
    with open(config_path, 'w') as f:
        yaml.dump(config, f)
    logger.print(f"Created new {config_path} with default parameters")

# Extract parameters
clsfeature = config['clsfeature']
rawdata = config['rawdata']
predtype = config['predtype']
seqlen = config['seqlen']
no_filters1 = config['no_filters1']
learning_rate = config['learning_rate']
batch_size = config['batch_size']
patience = config['patience']
max_epochs = config['max_epochs']
weight_decay = config['weight_decay']

# MLflow setup
mlflow.set_tracking_uri("./")
experiment_name = f"{dataset}-Attention"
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

# Load data
labels = []
hmm = []
seq = []
biGram_features0 = []
biGram_features1 = []
biGram_features2 = []
biGram_features3 = []
biGram_features4 = []
biGram_features5 = []

# Load all the filenames of HMM's
filelist = glob.glob(f'./data/{dataset}/{rawdata}/*.txt')

# Read all the labels of the given dataset
if dataset == "SCOPe":
    label_for_seq = pd.read_csv("./astral_2_08_final.csv")
else:
    label_for_seq = p.load_labels(f'./data/{dataset}_{predtype}_labels.txt')

# Read all the HMM matrices of the given dataset
for i in range(0, len(filelist)):
    seq_hmm, prob_hmm, extras_hmm = p.parse_hmm(filelist[i])
    tempseq = seq_hmm.upper()
    seq.append(tempseq)
    if dataset == "SCOPe":
        labels.append(label_for_seq.loc[label_for_seq["sequence"] == tempseq]["fold"].values[0])
    else:
        labels.append(label_for_seq[seq_hmm.upper()])
    if clsfeature:
        biGram_features0.append(((np.append((bigram_features0(prob_hmm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
        biGram_features1.append(((np.append((bigram_features1(prob_hmm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
        biGram_features2.append(((np.append((bigram_features2(prob_hmm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
        biGram_features3.append(((np.append((bigram_features3(prob_hmm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
        biGram_features4.append(((np.append((bigram_features4(prob_hmm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
        biGram_features5.append(((np.append((bigram_features5(prob_hmm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
    else:
        biGram_features0.append(bigram_features0(prob_hmm))
        biGram_features1.append(bigram_features1(prob_hmm))
        biGram_features2.append(bigram_features2(prob_hmm))
        biGram_features3.append(bigram_features3(prob_hmm))
        biGram_features4.append(bigram_features4(prob_hmm))
        biGram_features5.append(bigram_features5(prob_hmm))

    norm_hmm = prob_hmm + 0.01
    if len(norm_hmm) < seqlen:
        for j in range(seqlen - len(norm_hmm)):
            norm_hmm = np.concatenate((norm_hmm, norm_hmm[0] * 0))
    else:
        norm_hmm = norm_hmm[:seqlen]
    hmm.append(norm_hmm)

labels = np.array(labels)
encoder = LabelEncoder()
folds = encoder.fit_transform(labels)
num_classes = len(np.unique(folds))
foldlabels = pd.get_dummies(folds).values
sequences = np.array(seq)
biGram0 = torch.tensor(biGram_features0, dtype=torch.float32)
biGram1 = torch.tensor(biGram_features1, dtype=torch.float32)
biGram2 = torch.tensor(biGram_features2, dtype=torch.float32)
biGram3 = torch.tensor(biGram_features3, dtype=torch.float32)
biGram4 = torch.tensor(biGram_features4, dtype=torch.float32)
biGram5 = torch.tensor(biGram_features5, dtype=torch.float32)
bigrams = [biGram0, biGram1, biGram2, biGram3, biGram4, biGram5]
hmm = np.array(hmm, dtype=np.float32)
hmm = torch.from_numpy(hmm).float()

# Protein Dataset
class ProteinDataset(Dataset):
    def __init__(self, hmm, bigrams, labels):
        self.hmm = hmm
        self.bigrams = bigrams
        self.labels = labels

    def __len__(self):
        return len(self.hmm)

    def __getitem__(self, idx):
        sample = {
            'cnn_input': self.hmm[idx],
            'bigram_inputs': [self.bigrams[i][idx] for i in range(6)],
            'label': self.labels[idx]
        }
        return sample

# Attention Model
class AttentionModel(nn.Module):
    def __init__(self, num_classes, no_filters1=4, seqlen=200):
        super(AttentionModel, self).__init__()
        # CNN for HMM
        self.cnn = nn.Sequential(
            nn.Conv2d(1, no_filters1, kernel_size=5, stride=5, padding=2),
            nn.Tanh(),
            nn.MaxPool2d(kernel_size=3, stride=3, padding=1),
            nn.Flatten(),
        )
        # Attention block
        self.attention = nn.MultiheadAttention(embed_dim=2512, num_heads=2, kdim=2, vdim=2)
        self.norm1 = nn.LayerNorm(2512)
        self.ffn = nn.Sequential(
            nn.Linear(2512, 512),
            nn.Tanh(),
            nn.Linear(512, 2512),
            nn.Tanh()
        )
        self.norm2 = nn.LayerNorm(2512)
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(2512, 512),
            nn.Tanh(),
            nn.Linear(512, 128),
            nn.Tanh(),
            nn.Linear(128, num_classes)
        )
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, cnn_input, bigram_inputs, labels=None):
        # CNN processing
        cnn_input = cnn_input.unsqueeze(1)  # Add channel dimension
        cnn_out = self.cnn(cnn_input)  # [batch, cnn_features]
        cnn_out = cnn_out.unsqueeze(1)  # [batch, 1, cnn_features]
        
        # Concatenate bigram features
        bigram_out = torch.cat([bg.unsqueeze(1) for bg in bigram_inputs], dim=2)  # [batch, 1, bigram_features]
        hybrid_features = torch.cat([cnn_out, bigram_out], dim=2)  # [batch, 1, 2512]
        
        # Attention
        attn_output, _ = self.attention(hybrid_features, hybrid_features, hybrid_features)
        attn_output = self.norm1(attn_output + hybrid_features)  # Residual connection
        ffn_output = self.ffn(attn_output)
        attn_output = self.norm2(ffn_output + attn_output)  # Residual connection
        
        # Classification
        logits = self.classifier(attn_output.squeeze(1))
        
        if labels is not None:
            loss = self.criterion(logits, labels)
            return {"logits": logits, "loss": loss}
        return {"logits": logits}

# Early Stopper
class EarlyStopper:
    def __init__(self, patience=1, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_validation_loss = np.inf

    def early_stop(self, validation_loss):
        if validation_loss < self.min_validation_loss:
            self.min_validation_loss = validation_loss
            self.counter = 0
            # save(model, optimizer)
        elif validation_loss > (self.min_validation_loss + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False

def save(model, optimizer):
    filepath = f"{train_dir}/best_model.pth"
    state = {
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(),
    }
    torch.save(state, filepath)

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.print(f"Using device: {device}")

# Initial train-test split
splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(sequences, folds))

# Prepare train and test sets
X_train_full = hmm[train_idx]
Y_train_full = folds[train_idx]
labels_train_full = labels[train_idx]
bigrams_train_full = [b[train_idx] for b in bigrams]

X_test = hmm[test_idx]
Y_test = folds[test_idx]
bigrams_test = [b[test_idx] for b in bigrams]

# Compute class weights for full training set
class_counts = Counter(labels_train_full)
class_weights = {i: len(labels_train_full) / (num_classes * count) for i, count in class_counts.items()}
weights = np.array([class_weights.get(i, 1.0) for i in range(num_classes)])
weights = weights / weights.sum() * num_classes
class_weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)

# Start MLflow parent run for training
with mlflow.start_run(run_name="train") as parent_train_run:
    # Log parameters
    for key, value in config.items():
        mlflow.log_param(key, value)
    mlflow.set_tag("run_type", "parent_train")
    mlflow.set_tag("dataset", dataset)
    mlflow.set_tag("model", model_name)

    acc_k_fold = []
    epochs_per_fold = []
    fold_results = []

    kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    for fold, (train, val) in enumerate(kf.split(X_train_full, Y_train_full), 1):
        logger.print(f"Training Fold-{fold}...")
        
        # Start MLflow child run for fold
        with mlflow.start_run(run_name=f"fold-{fold}", nested=True) as fold_run:
            mlflow.set_tag("fold", fold)
            mlflow.set_tag("run_type", "fold")
            mlflow.set_tag("dataset", dataset)
            mlflow.set_tag("model", model_name)
            
            # Prepare fold data
            X_train = X_train_full[train]
            X_val = X_train_full[val]
            Y_train = Y_train_full[train]
            Y_val = Y_train_full[val]
            bigrams_train = [b[train] for b in bigrams_train_full]
            bigrams_val = [b[val] for b in bigrams_train_full]
            
            # Compute class weights for this fold
            fold_class_counts = Counter(Y_train_full[train])
            fold_class_weights = {i: len(Y_train_full[train]) / (num_classes * count) for i, count in fold_class_counts.items()}
            fold_weights = np.array([fold_class_weights.get(i, 1.0) for i in range(num_classes)])
            fold_weights = fold_weights / fold_weights.sum() * num_classes
            fold_class_weights_tensor = torch.tensor(fold_weights, dtype=torch.float32).to(device)
            
            # Create datasets
            train_dataset = ProteinDataset(X_train, bigrams_train, Y_train)
            val_dataset = ProteinDataset(X_val, bigrams_val, Y_val)
            
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
            
            # Initialize model and optimizer
            model = AttentionModel(num_classes, no_filters1, seqlen).to(device)
            model.criterion = nn.CrossEntropyLoss(weight=fold_class_weights_tensor)
            optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
            early_stopper = EarlyStopper(patience=patience, min_delta=0)
            
            train_losses = []
            val_losses = []
            
            for epoch in tqdm(range(max_epochs), desc=f"Fold-{fold}"):
                model.train()
                epoch_train_loss = 0.0
                correct = 0
                total = 0
                for batch in train_loader:
                    cnn_input = batch['cnn_input'].to(device)
                    bigram_inputs = [bg.to(device) for bg in batch['bigram_inputs']]
                    labels = batch['label'].to(device)
                    
                    optimizer.zero_grad()
                    outputs = model(cnn_input, bigram_inputs, labels)
                    loss = outputs["loss"]
                    loss.backward()
                    optimizer.step()
                    epoch_train_loss += loss.item()
                    
                    _, predicted = torch.max(outputs["logits"], 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
                
                epoch_train_loss /= len(train_loader)
                train_acc = correct / total
                train_losses.append(epoch_train_loss)
                mlflow.log_metric("train_loss", epoch_train_loss, step=epoch)
                mlflow.log_metric("train_accuracy", train_acc, step=epoch)
                
                model.eval()
                val_loss = 0.0
                correct = 0
                total = 0
                y_true = []
                y_pred = []
                y_pred_proba = []
                with torch.no_grad():
                    for batch in val_loader:
                        cnn_input = batch['cnn_input'].to(device)
                        bigram_inputs = [bg.to(device) for bg in batch['bigram_inputs']]
                        labels = batch['label'].to(device)
                        
                        outputs = model(cnn_input, bigram_inputs)
                        logits = outputs["logits"]
                        loss = model.criterion(logits, labels)
                        val_loss += loss.item()
                        
                        _, predicted = torch.max(logits, 1)
                        total += labels.size(0)
                        correct += (predicted == labels).sum().item()
                        y_true.append(labels.cpu().numpy())
                        y_pred.append(predicted.cpu().numpy())
                        y_pred_proba.append(torch.softmax(logits, dim=1).cpu().numpy())
                
                val_acc = correct / total
                val_loss /= len(val_loader)
                val_losses.append(val_loss)
                mlflow.log_metric("val_loss", val_loss, step=epoch)
                mlflow.log_metric("val_accuracy", val_acc, step=epoch)
                
                if early_stopper.early_stop(val_loss):
                    logger.print(f"Early stopping at epoch {epoch+1}")
                    epochs_per_fold.append(epoch + 1)
                    break
            else:
                epochs_per_fold.append(max_epochs)
            
            # Plot and log loss curves
            plot_loss_curves(train_losses, val_losses, f"{train_dir}/{fold}/figures/loss_curve.png")
            mlflow.log_artifact(f"{train_dir}/{fold}/figures/loss_curve.png")
            
            # Final evaluation on validation set
            model.eval()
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
            
            # Save fold results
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
            
            acc_k_fold.append(val_acc)
    
    # Save and log fold results to CSV
    fold_df = pd.DataFrame(fold_results)
    fold_df.to_csv(f"{train_dir}/results.csv", index=False)
    mlflow.log_artifact(f"{train_dir}/results.csv")
    
    # Log average metrics to parent run
    mlflow.log_metric("mean_val_accuracy", np.mean(acc_k_fold))
    mlflow.log_metric("mean_epochs_trained", np.mean(epochs_per_fold))

# logger.print K-fold results
resdata = f"Class Features = {clsfeature} -- 10-cross fold accuracy of Protein {predtype} Prediction of {dataset} using {rawdata} is :{np.mean(acc_k_fold)}\n"
logger.print(resdata)
logger.print("10 Fold Accuracies:", acc_k_fold)
logger.print("Epochs per Fold:", epochs_per_fold)
logger.print("Average Epochs:", int(np.mean(epochs_per_fold)))

# Final training on full training set
logger.print("Training final model on full training set...")
avg_epochs = int(np.mean(epochs_per_fold))

# Create datasets for final training and testing
final_train_dataset = ProteinDataset(X_train_full, bigrams_train_full, Y_train_full)
final_test_dataset = ProteinDataset(X_test, bigrams_test, Y_test)

final_train_loader = DataLoader(final_train_dataset, batch_size=batch_size, shuffle=True)
final_test_loader = DataLoader(final_test_dataset, batch_size=1, shuffle=False)

# Start MLflow run for test
with mlflow.start_run(run_name="test") as test_run:
    # Log parameters
    for key, value in config.items():
        mlflow.log_param(key, value)
    mlflow.set_tag("run_type", "test")
    mlflow.set_tag("dataset", dataset)
    mlflow.set_tag("model", model_name)
    
    # Initialize model and optimizer
    final_model = AttentionModel(num_classes, no_filters1, seqlen).to(device)
    final_model.criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = optim.Adam(final_model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    final_model.train()
    train_losses = []
    for epoch in tqdm(range(avg_epochs), desc="Final Training"):
        epoch_train_loss = 0.0
        correct = 0
        total = 0
        for batch in final_train_loader:
            cnn_input = batch['cnn_input'].to(device)
            bigram_inputs = [bg.to(device) for bg in batch['bigram_inputs']]
            labels = batch['label'].to(device)
            
            optimizer.zero_grad()
            outputs = final_model(cnn_input, bigram_inputs, labels)
            loss = outputs["loss"]
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()
            
            _, predicted = torch.max(outputs["logits"], 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        epoch_train_loss /= len(final_train_loader)
        train_acc = correct / total
        train_losses.append(epoch_train_loss)
        mlflow.log_metric("train_loss", epoch_train_loss, step=epoch)
        mlflow.log_metric("train_accuracy", train_acc, step=epoch)
    
    # Plot and log loss curves (no validation loss for final training)
    plot_loss_curves(train_losses, None, f"{test_dir}/figures/loss_curve.png")
    mlflow.log_artifact(f"{test_dir}/figures/loss_curve.png")
    
    # Evaluate on test set
    final_model.eval()
    correct = 0
    total = 0
    test_loss = 0.0
    y_true = []
    y_pred = []
    y_pred_proba = []
    with torch.no_grad():
        for batch in final_test_loader:
            cnn_input = batch['cnn_input'].to(device)
            bigram_inputs = [bg.to(device) for bg in batch['bigram_inputs']]
            labels = batch['label'].to(device)
            
            outputs = final_model(cnn_input, bigram_inputs)
            logits = outputs["logits"]
            loss = final_model.criterion(logits, labels)
            test_loss += loss.item()
            
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            y_true.append(labels.cpu().numpy())
            y_pred.append(predicted.cpu().numpy())
            y_pred_proba.append(torch.softmax(logits, dim=1).cpu().numpy())
    
    test_acc = correct / total
    test_loss /= len(final_test_loader)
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
    logger.print("# of Labels:", foldlabels.shape[1])