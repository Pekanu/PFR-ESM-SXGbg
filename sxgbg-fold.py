import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from tqdm import tqdm
import os
import yaml
import argparse
from collections import Counter
import mlflow
import subprocess
import parse_files as p
from features import bigram_features0, bigram_features1, bigram_features2, bigram_features3, bigram_features4, bigram_features5
from helper import plot_roc_curve, plot_confusion_matrix, plot_loss_curves, set_seeds, Logger

# Argument parser
parser = argparse.ArgumentParser(description='Protein Fold Recognition with SXGbg-Fold Model')
parser.add_argument('--dataset', type=str, choices=['SCOPe', 'DD', 'EDD', 'TG'], default='SCOPe', help='Dataset to use')
args = parser.parse_args()
dataset = args.dataset

# Set random seeds for reproducibility
set_seeds(0)

# Default configuration
default_config = {
    'dataset': dataset,
    'model': 'SXGbg-Fold',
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
experiment_name = f"{dataset}-SXGbg-Fold"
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

# Initialize data containers
labels = []
hmm = []
pssm = []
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

# Read all the HMM and PSSM matrices of the given dataset
for i in range(0, len(filelist)):
    if rawdata == 'hmm':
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
            biGram_features2.append(bigram_features2(prob_hmm))
            biGram_features3.append(bigram_features3(prob_hmm))
            biGram_features4.append(bigram_features4(prob_hmm))
            biGram_features1.append(bigram_features1(prob_hmm))
            biGram_features5.append(bigram_features5(prob_hmm))

        norm_hmm = prob_hmm + 0.01
        if len(norm_hmm) < seqlen:
            for j in range(seqlen - len(norm_hmm)):
                norm_hmm = np.concatenate((norm_hmm, norm_hmm[0] * 0))
        else:
            norm_hmm = norm_hmm[:seqlen]
        hmm.append(norm_hmm)
    else:
        seq_pssm, prob_pssm, lprob_pssm, extra_pssm = p.parse_pssm(filelist[i])
        tempseq = seq_pssm.upper()
        seq.append(tempseq)
        labels.append(label_for_seq[seq_pssm.upper()])
        if clsfeature:
            biGram_features0.append(((np.append((bigram_features0(prob_pssm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
            biGram_features1.append(((np.append((bigram_features1(prob_pssm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
            biGram_features2.append(((np.append((bigram_features2(prob_pssm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
            biGram_features3.append(((np.append((bigram_features3(prob_pssm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
            biGram_features4.append(((np.append((bigram_features4(prob_pssm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
            biGram_features5.append(((np.append((bigram_features5(prob_pssm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
        else:
            biGram_features0.append(bigram_features0(prob_pssm))
            biGram_features2.append(bigram_features2(prob_pssm))
            biGram_features3.append(bigram_features3(prob_pssm))
            biGram_features4.append(bigram_features4(prob_pssm))
            biGram_features1.append(bigram_features1(prob_pssm))
            biGram_features5.append(bigram_features5(prob_pssm))

        norm_pssm = prob_pssm + 0.01
        if len(norm_pssm) < seqlen:
            for j in range(seqlen - len(norm_pssm)):
                norm_pssm = np.concatenate((norm_pssm, norm_pssm[0] * 0))
        else:
            norm_pssm = norm_pssm[:seqlen]
        pssm.append(norm_pssm)

labels = np.array(labels)
num_classes = len(np.unique(labels))
foldlabels = pd.get_dummies(labels).values
sequences = np.array(seq)
biGram0 = np.array(biGram_features0)
biGram1 = np.array(biGram_features1)
biGram2 = np.array(biGram_features2)
biGram3 = np.array(biGram_features3)
biGram4 = np.array(biGram_features4)
biGram5 = np.array(biGram_features5)
hmm = np.array(hmm)
pssm = np.array(pssm)

if rawdata == 'hmm':
    matrixdata = hmm
else:
    matrixdata = pssm

# PyTorch Model Definition
class SXGbgFoldModel(nn.Module):
    def __init__(self, num_classes, bigram_shapes):
        super(SXGbgFoldModel, self).__init__()
        self.conv1 = nn.Conv2d(1, no_filters1, kernel_size=5, stride=5, padding=2)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=3, padding=1)
        self.flatten = nn.Flatten()
        
        cnn_out_size = self._get_cnn_output_size()
        self.bigram_shapes = bigram_shapes
        bigram_sizes = [shape[1] * shape[2] for shape in bigram_shapes]
        
        total_input_size = cnn_out_size + sum(bigram_sizes)
        self.fc1 = nn.Linear(total_input_size, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, num_classes)
        
        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=1)

    def _get_cnn_output_size(self):
        with torch.no_grad():
            x = torch.zeros(1, 1, seqlen, 20)
            x = self.conv1(x)
            x = self.pool(x)
            x = self.flatten(x)
            return x.shape[1]

    def forward(self, cnn_input, bigram_inputs):
        x = cnn_input.unsqueeze(1)
        x = self.tanh(self.conv1(x))
        x = self.pool(x)
        cnn_out = self.flatten(x)
        
        bigram_outs = [self.flatten(bigram) for bigram in bigram_inputs]
        x = torch.cat([cnn_out] + bigram_outs, dim=1)
        
        x = self.tanh(self.fc1(x))
        x = self.tanh(self.fc2(x))
        x = self.fc3(x)
        return x

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.print(f"Using device: {device}")

# Initial train-test split
splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(sequences, labels))

# Prepare train and test sets
X_train_full = matrixdata[train_idx]
Y_train_full = foldlabels[train_idx]
seq_train_full = sequences[train_idx]
labels_train_full = labels[train_idx]
biGram0_train_full = biGram0[train_idx]
biGram1_train_full = biGram1[train_idx]
biGram2_train_full = biGram2[train_idx]
biGram3_train_full = biGram3[train_idx]
biGram4_train_full = biGram4[train_idx]
biGram5_train_full = biGram5[train_idx]

X_test = matrixdata[test_idx]
Y_test = foldlabels[test_idx]
biGram0_test = biGram0[test_idx]
biGram1_test = biGram1[test_idx]
biGram2_test = biGram2[test_idx]
biGram3_test = biGram3[test_idx]
biGram4_test = biGram4[test_idx]
biGram5_test = biGram5[test_idx]

# Compute class weights for full training set
class_counts = Counter(labels_train_full)
class_weights = {i: len(labels_train_full) / (num_classes * count) for i, count in class_counts.items()}
weights = np.array([class_weights.get(i, 1.0) for i in range(num_classes)])
weights = weights / weights.sum() * num_classes  # Normalize to sum to num_classes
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

    for fold, (train, val) in enumerate(kf.split(seq_train_full, labels_train_full), 1):
        logger.print(f"Training Fold-{fold}...")
        
        # Start MLflow child run for fold
        with mlflow.start_run(run_name=f"fold-{fold}", nested=True) as fold_run:
            mlflow.set_tag("fold", fold)
            mlflow.set_tag("run_type", "fold")
            mlflow.set_tag("dataset", dataset)
            mlflow.set_tag("model", model_name)
            
            X_train = X_train_full[train]
            X_val = X_train_full[val]
            Y_train = Y_train_full[train]
            Y_val = Y_train_full[val]
            X_biGram0_Train = biGram0_train_full[train]
            X_biGram0_Val = biGram0_train_full[val]
            X_biGram1_Train = biGram1_train_full[train]
            X_biGram1_Val = biGram1_train_full[val]
            X_biGram2_Train = biGram2_train_full[train]
            X_biGram2_Val = biGram2_train_full[val]
            X_biGram3_Train = biGram3_train_full[train]
            X_biGram3_Val = biGram3_train_full[val]
            X_biGram4_Train = biGram4_train_full[train]
            X_biGram4_Val = biGram4_train_full[val]
            X_biGram5_Train = biGram5_train_full[train]
            X_biGram5_Val = biGram5_train_full[val]
            
            # Compute class weights for this fold
            fold_class_counts = Counter(labels_train_full[train])
            fold_class_weights = {i: len(labels_train_full[train]) / (num_classes * count) for i, count in fold_class_counts.items()}
            fold_weights = np.array([fold_class_weights.get(i, 1.0) for i in range(num_classes)])
            fold_weights = fold_weights / fold_weights.sum() * num_classes
            fold_class_weights_tensor = torch.tensor(fold_weights, dtype=torch.float32).to(device)
            
            X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
            X_val = torch.tensor(X_val, dtype=torch.float32).to(device)
            Y_train = torch.tensor(Y_train, dtype=torch.float32).to(device)
            Y_val = torch.tensor(Y_val, dtype=torch.float32).to(device)
            
            bigram_train = [
                torch.tensor(X_biGram0_Train, dtype=torch.float32).to(device),
                torch.tensor(X_biGram1_Train, dtype=torch.float32).to(device),
                torch.tensor(X_biGram2_Train, dtype=torch.float32).to(device),
                torch.tensor(X_biGram3_Train, dtype=torch.float32).to(device),
                torch.tensor(X_biGram4_Train, dtype=torch.float32).to(device),
                torch.tensor(X_biGram5_Train, dtype=torch.float32).to(device)
            ]
            bigram_val = [
                torch.tensor(X_biGram0_Val, dtype=torch.float32).to(device),
                torch.tensor(X_biGram1_Val, dtype=torch.float32).to(device),
                torch.tensor(X_biGram2_Val, dtype=torch.float32).to(device),
                torch.tensor(X_biGram3_Val, dtype=torch.float32).to(device),
                torch.tensor(X_biGram4_Val, dtype=torch.float32).to(device),
                torch.tensor(X_biGram5_Val, dtype=torch.float32).to(device)
            ]
            
            train_dataset = torch.utils.data.TensorDataset(X_train, *bigram_train, Y_train)
            val_dataset = torch.utils.data.TensorDataset(X_val, *bigram_val, Y_val)
            
            train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1, shuffle=False)
            
            bigram_shapes = [X_biGram0_Train.shape, X_biGram1_Train.shape, X_biGram2_Train.shape,
                             X_biGram3_Train.shape, X_biGram4_Train.shape, X_biGram5_Train.shape]
            model = SXGbgFoldModel(num_classes, bigram_shapes).to(device)
            
            criterion = nn.CrossEntropyLoss(weight=fold_class_weights_tensor)
            optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
            
            best_val_acc = 0.0
            patience_counter = 0
            load_file = f"{train_dir}/{fold}/best_model.pth"
            train_losses = []
            val_losses = []
            
            for epoch in tqdm(range(max_epochs), desc=f"Fold-{fold}"):
                model.train()
                epoch_train_loss = 0.0
                for batch in train_loader:
                    cnn_input = batch[0]
                    bigram_inputs = batch[1:-1]
                    labels = batch[-1].argmax(dim=1)
                    
                    optimizer.zero_grad()
                    outputs = model(cnn_input, bigram_inputs)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                    epoch_train_loss += loss.item()
                
                epoch_train_loss /= len(train_loader)
                train_losses.append(epoch_train_loss)
                mlflow.log_metric("train_loss", epoch_train_loss, step=epoch)
                
                model.eval()
                correct = 0
                total = 0
                val_loss = 0.0
                y_true = []
                y_pred = []
                y_pred_proba = []
                with torch.no_grad():
                    for batch in val_loader:
                        cnn_input = batch[0]
                        bigram_inputs = batch[1:-1]
                        labels = batch[-1].argmax(dim=1)
                        
                        outputs = model(cnn_input, bigram_inputs)
                        val_loss += criterion(outputs, labels).item()
                        _, predicted = torch.max(outputs, 1)
                        total += labels.size(0)
                        correct += (predicted == labels).sum().item()
                        y_true.append(labels.cpu().numpy())
                        y_pred.append(predicted.cpu().numpy())
                        y_pred_proba.append(torch.softmax(outputs, dim=1).cpu().numpy())
                
                val_acc = correct / total
                val_loss /= len(val_loader)
                val_losses.append(val_loss)
                mlflow.log_metric("val_loss", val_loss, step=epoch)
                mlflow.log_metric("val_accuracy", val_acc, step=epoch)
                
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    # torch.save(model.state_dict(), load_file)
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= patience:
                    logger.print(f"Early stopping at epoch {epoch+1}")
                    epochs_per_fold.append(epoch + 1)
                    break
            else:
                epochs_per_fold.append(max_epochs)
            
            # Plot and log loss curves
            plot_loss_curves(train_losses, val_losses, f"{train_dir}/{fold}/figures/loss_curve.png")
            mlflow.log_artifact(f"{train_dir}/{fold}/figures/loss_curve.png")
            
            # model.load_state_dict(torch.load(load_file))
            model.eval()
            y_true = []
            y_pred = []
            y_pred_proba = []
            val_loss = 0.0
            correct = 0
            total = 0
            with torch.no_grad():
                for batch in val_loader:
                    cnn_input = batch[0]
                    bigram_inputs = batch[1:-1]
                    labels = batch[-1].argmax(dim=1)
                    
                    outputs = model(cnn_input, bigram_inputs)
                    val_loss += criterion(outputs, labels).item()
                    _, predicted = torch.max(outputs, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
                    y_true.append(labels.cpu().numpy())
                    y_pred.append(predicted.cpu().numpy())
                    y_pred_proba.append(torch.softmax(outputs, dim=1).cpu().numpy())
            
            val_acc = correct / total
            val_loss /= len(val_loader)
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

X_train_full = torch.tensor(X_train_full, dtype=torch.float32).to(device)
Y_train_full = torch.tensor(Y_train_full, dtype=torch.float32).to(device)
bigram_train_full = [
    torch.tensor(biGram0_train_full, dtype=torch.float32).to(device),
    torch.tensor(biGram1_train_full, dtype=torch.float32).to(device),
    torch.tensor(biGram2_train_full, dtype=torch.float32).to(device),
    torch.tensor(biGram3_train_full, dtype=torch.float32).to(device),
    torch.tensor(biGram4_train_full, dtype=torch.float32).to(device),
    torch.tensor(biGram5_train_full, dtype=torch.float32).to(device)
]

X_test = torch.tensor(X_test, dtype=torch.float32).to(device)
Y_test = torch.tensor(Y_test, dtype=torch.float32).to(device)
bigram_test = [
    torch.tensor(biGram0_test, dtype=torch.float32).to(device),
    torch.tensor(biGram1_test, dtype=torch.float32).to(device),
    torch.tensor(biGram2_test, dtype=torch.float32).to(device),
    torch.tensor(biGram3_test, dtype=torch.float32).to(device),
    torch.tensor(biGram4_test, dtype=torch.float32).to(device),
    torch.tensor(biGram5_test, dtype=torch.float32).to(device)
]

final_train_dataset = torch.utils.data.TensorDataset(X_train_full, *bigram_train_full, Y_train_full)
final_test_dataset = torch.utils.data.TensorDataset(X_test, *bigram_test, Y_test)

final_train_loader = torch.utils.data.DataLoader(final_train_dataset, batch_size=batch_size, shuffle=True)
final_test_loader = torch.utils.data.DataLoader(final_test_dataset, batch_size=1, shuffle=False)

# Start MLflow run for test
with mlflow.start_run(run_name="test") as test_run:
    # Log parameters
    for key, value in config.items():
        mlflow.log_param(key, value)
    mlflow.set_tag("run_type", "test")
    mlflow.set_tag("dataset", dataset)
    mlflow.set_tag("model", model_name)
    
    bigram_shapes = [biGram0_train_full.shape, biGram1_train_full.shape, biGram2_train_full.shape,
                     biGram3_train_full.shape, biGram4_train_full.shape, biGram5_train_full.shape]
    final_model = SXGbgFoldModel(num_classes, bigram_shapes).to(device)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = optim.Adam(final_model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    final_model.train()
    train_losses = []
    for epoch in tqdm(range(avg_epochs), desc="Final Training"):
        epoch_train_loss = 0.0
        for batch in final_train_loader:
            cnn_input = batch[0]
            bigram_inputs = batch[1:-1]
            labels = batch[-1].argmax(dim=1)
            
            optimizer.zero_grad()
            outputs = final_model(cnn_input, bigram_inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()
        
        epoch_train_loss /= len(final_train_loader)
        train_losses.append(epoch_train_loss)
        mlflow.log_metric("train_loss", epoch_train_loss, step=epoch)
    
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
            cnn_input = batch[0]
            bigram_inputs = batch[1:-1]
            labels = batch[-1].argmax(dim=1)
            
            outputs = final_model(cnn_input, bigram_inputs)
            test_loss += criterion(outputs, labels).item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            y_true.append(labels.cpu().numpy())
            y_pred.append(predicted.cpu().numpy())
            y_pred_proba.append(torch.softmax(outputs, dim=1).cpu().numpy())
    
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