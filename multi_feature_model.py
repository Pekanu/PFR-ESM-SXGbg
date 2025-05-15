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
from transformers import AutoTokenizer, AutoModel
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
parser = argparse.ArgumentParser(description='Protein Fold Recognition with Multi-Feature Model')
parser.add_argument('--dataset', type=str, choices=['SCOPe', 'DD', 'EDD', 'TG'], default='SCOPe', help='Dataset to use')
args = parser.parse_args()
dataset = args.dataset

# Set random seeds for reproducibility
set_seeds(0)

# Default configuration
default_config = {
    'dataset': dataset,
    'model': 'MultiFeatureModel',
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
experiment_name = f"{dataset}-MultiFeatureModel"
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

# Load ESM-2 model
checkpoint = "facebook/esm2_t6_8M_UR50D"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
esm = AutoModel.from_pretrained(checkpoint, add_pooling_layer=False)

# CNN Model
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.cnn_layers = nn.Sequential(
            nn.Conv2d(1, no_filters1, kernel_size=5, stride=5, padding=5),
            nn.BatchNorm2d(no_filters1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=3),
        )
        self.flatten = nn.Flatten()

    def forward(self, x):
        x = self.cnn_layers(x)
        x = self.flatten(x)
        return x

# Protein Dataset
class ProteinDataset(Dataset):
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
        sequence = self.sequences[idx]
        cnn_out = self.cnn_model(self.hmm[idx].unsqueeze(0).unsqueeze(0))
        bigram0, bigram1, bigram2, bigram3, bigram4, bigram5 = self.bigrams[0][idx], self.bigrams[1][idx], self.bigrams[2][idx], self.bigrams[3][idx], self.bigrams[4][idx], self.bigrams[5][idx]
        label = self.labels[idx]
        if self.esm_input:
            self.esm_model.eval()
            esm_hidden_states = self.esm_model(**self.tokenizer(sequence, return_tensors="pt"))
            esm_out = esm_hidden_states.last_hidden_state[:, 0, :]
            final_input = torch.cat((esm_out, cnn_out, bigram0, bigram1, bigram2, bigram3, bigram4, bigram5), 1)
        else:
            final_input = torch.cat((cnn_out, bigram0, bigram1, bigram2, bigram3, bigram4, bigram5), 1)
        sample["input"] = final_input.squeeze(0)
        sample["label"] = label
        return sample

# Neural Network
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

# Initialize models
cnn = CNN().to(device)
esm = esm.to(device)
ds = ProteinDataset(sequences, bigrams, hmm, folds, tokenizer, esm, cnn, esm_input=True)
input_dim = ds[0]["input"].shape[0]
model = NeuralNet(input_dim, 512, 128, num_classes).to(device)

# Initial train-test split
splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(sequences, folds))

# Prepare train and test sets
X_train_full = sequences[train_idx]
Y_train_full = folds[train_idx]
labels_train_full = labels[train_idx]
biGram0_train_full = biGram0[train_idx]
biGram1_train_full = biGram1[train_idx]
biGram2_train_full = biGram2[train_idx]
biGram3_train_full = biGram3[train_idx]
biGram4_train_full = biGram4[train_idx]
biGram5_train_full = biGram5[train_idx]
bigrams_train_full = [biGram0_train_full, biGram1_train_full, biGram2_train_full, biGram3_train_full, biGram4_train_full, biGram5_train_full]
hmm_train_full = hmm[train_idx]

X_test = sequences[test_idx]
Y_test = folds[test_idx]
biGram0_test = biGram0[test_idx]
biGram1_test = biGram1[test_idx]
biGram2_test = biGram2[test_idx]
biGram3_test = biGram3[test_idx]
biGram4_test = biGram4[test_idx]
biGram5_test = biGram5[test_idx]
bigrams_test = [biGram0_test, biGram1_test, biGram2_test, biGram3_test, biGram4_test, biGram5_test]
hmm_test = hmm[test_idx]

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
            hmm_train = hmm_train_full[train]
            hmm_val = hmm_train_full[val]
            
            # Compute class weights for this fold
            fold_class_counts = Counter(Y_train_full[train])
            fold_class_weights = {i: len(Y_train_full[train]) / (num_classes * count) for i, count in fold_class_counts.items()}
            fold_weights = np.array([fold_class_weights.get(i, 1.0) for i in range(num_classes)])
            fold_weights = fold_weights / fold_weights.sum() * num_classes
            fold_class_weights_tensor = torch.tensor(fold_weights, dtype=torch.float32).to(device)
            
            # Create datasets
            train_dataset = ProteinDataset(X_train, bigrams_train, hmm_train, Y_train, tokenizer, esm, cnn, esm_input=True)
            val_dataset = ProteinDataset(X_val, bigrams_val, hmm_val, Y_val, tokenizer, esm, cnn, esm_input=True)
            
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
            
            # Initialize model and optimizer
            model = NeuralNet(input_dim, 512, 128, num_classes).to(device)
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
                    inputs = batch["input"].to(device)
                    labels = batch["label"].to(device)
                    
                    optimizer.zero_grad()
                    outputs = model(inputs, labels)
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
                        inputs = batch["input"].to(device)
                        labels = batch["label"].to(device)
                        
                        outputs = model(inputs)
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
            
            # Evaluate on validation set
            model.eval()
            y_true = []
            y_pred = []
            y_pred_proba = []
            val_loss = 0.0
            correct = 0
            total = 0
            with torch.no_grad():
                for batch in val_loader:
                    inputs = batch["input"].to(device)
                    labels = batch["label"].to(device)
                    
                    outputs = model(inputs)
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
resdata = f"Class Features = {clsfeature} -- 10-cross fold accuracy of Protein {predtype} Prediction of {dataset} using {rawdata} and ESM-2 is :{np.mean(acc_k_fold)}\n"
logger.print(resdata)
logger.print("10 Fold Accuracies:", acc_k_fold)
logger.print("Epochs per Fold:", epochs_per_fold)
logger.print("Average Epochs:", int(np.mean(epochs_per_fold)))

# Final training on full training set
logger.print("Training final model on full training set...")
avg_epochs = int(np.mean(epochs_per_fold))

# Create datasets for final training and testing
final_train_dataset = ProteinDataset(X_train_full, bigrams_train_full, hmm_train_full, Y_train_full, tokenizer, esm, cnn, esm_input=True)
final_test_dataset = ProteinDataset(X_test, bigrams_test, hmm_test, Y_test, tokenizer, esm, cnn, esm_input=True)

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
    final_model = NeuralNet(input_dim, 512, 128, num_classes).to(device)
    final_model.criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = optim.Adam(final_model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    final_model.train()
    train_losses = []
    for epoch in tqdm(range(avg_epochs), desc="Final Training"):
        epoch_train_loss = 0.0
        correct = 0
        total = 0
        for batch in final_train_loader:
            inputs = batch["input"].to(device)
            labels = batch["label"].to(device)
            
            optimizer.zero_grad()
            outputs = final_model(inputs, labels)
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
            inputs = batch["input"].to(device)
            labels = batch["label"].to(device)
            
            outputs = final_model(inputs)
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