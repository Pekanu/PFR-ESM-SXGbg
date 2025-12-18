import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm
import parse_files as p
from features import bigram_features0, bigram_features1, bigram_features2, bigram_features3, bigram_features4, bigram_features5

# Set random seeds for reproducibility
np.random.seed(0)
torch.manual_seed(0)
if torch.cuda.is_available():
    torch.cuda.manual_seed(0)

# Configuration (matching TensorFlow code)
clsfeature = False
rawdata = 'hmm'
predtype = 'Fold'
dataset = 'scope'
seqlen = 200
no_filters1 = 4
learning_rate = 0.001
batch_size = 32
patience = 50
max_epochs = 500
weight_decay = 0.01  # L2 regularization for final layer only

# Data loading and preprocessing (identical to TensorFlow)
labels = []
hmm = []
seq = []
biGram_features0 = []
biGram_features1 = []
biGram_features2 = []
biGram_features3 = []
biGram_features4 = []
biGram_features5 = []

# Load all the filenames of HMMs
filelist = glob.glob(f'../data/{dataset}/{rawdata}/*.txt')

# Read labels for the 'scope' dataset
label_for_seq = pd.read_csv("./astral_2_08_final.csv")

# Process HMM data and bigram features
for i in range(0, len(filelist)):
    seq_hmm, prob_hmm, extras_hmm = p.parse_hmm(filelist[i])
    tempseq = seq_hmm.upper()
    seq.append(tempseq)
    labels.append(label_for_seq.loc[label_for_seq["sequence"] == tempseq]["fold"].values[0])
    if clsfeature:
        biGram_features0.append(np.append(bigram_features0(prob_hmm), p.get_class_label(dataset, label_for_seq[tempseq])).reshape(1, -1))
        biGram_features1.append(np.append(bigram_features1(prob_hmm), p.get_class_label(dataset, label_for_seq[tempseq])).reshape(1, -1))
        biGram_features2.append(np.append(bigram_features2(prob_hmm), p.get_class_label(dataset, label_for_seq[tempseq])).reshape(1, -1))
        biGram_features3.append(np.append(bigram_features3(prob_hmm), p.get_class_label(dataset, label_for_seq[tempseq])).reshape(1, -1))
        biGram_features4.append(np.append(bigram_features4(prob_hmm), p.get_class_label(dataset, label_for_seq[tempseq])).reshape(1, -1))
        biGram_features5.append(np.append(bigram_features5(prob_hmm), p.get_class_label(dataset, label_for_seq[tempseq])).reshape(1, -1))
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

# Convert to arrays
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
matrixdata = np.array(hmm)

# Log data shapes for debugging (matching TensorFlow)
print(f"matrixdata shape: {matrixdata.shape}")
print(f"foldlabels shape: {foldlabels.shape}")
print(f"biGram0 shape: {biGram0.shape}")
print(f"sequences shape: {sequences.shape}")

# Define the model (exact replication of TensorFlow architecture)
class SXGbgFoldModel(nn.Module):
    def __init__(self, num_classes, bigram_shapes):
        super(SXGbgFoldModel, self).__init__()
        # CNN branch: Conv2D(4 filters, 5x5, stride=5, padding='same', tanh) + MaxPooling2D(3x3, stride=3, padding='same')
        self.conv1 = nn.Conv2d(1, no_filters1, kernel_size=5, stride=5, padding=2)  # padding=2 for 'same' padding
        self.pool = nn.MaxPool2d(kernel_size=3, stride=3, padding=1)  # padding=1 for 'same' padding
        self.flatten = nn.Flatten()
        
        # Calculate CNN output size
        cnn_out_size = self._get_cnn_output_size()
        bigram_sizes = [shape[1] * shape[2] for shape in bigram_shapes]
        
        # Dense layers: 512 (tanh) -> 128 (tanh) -> num_classes (softmax with L2)
        total_input_size = cnn_out_size + sum(bigram_sizes)
        self.fc1 = nn.Linear(total_input_size, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, num_classes)
        
        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=1)
        
        # Initialize weights to match TensorFlow's Glorot uniform
        nn.init.xavier_uniform_(self.conv1.weight)
        nn.init.zeros_(self.conv1.bias)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        nn.init.xavier_uniform_(self.fc3.weight)
        nn.init.zeros_(self.fc3.bias)

    def _get_cnn_output_size(self):
        with torch.no_grad():
            x = torch.zeros(1, 1, seqlen, 20)
            x = self.conv1(x)
            x = self.pool(x)
            x = self.flatten(x)
            return x.shape[1]

    def forward(self, cnn_input, bigram_inputs):
        # CNN branch
        x = cnn_input.unsqueeze(1)  # Add channel dimension (N, 1, seqlen, 20)
        x = self.tanh(self.conv1(x))
        x = self.pool(x)
        cnn_out = self.flatten(x)
        
        # Bigram inputs
        bigram_outs = [self.flatten(bigram) for bigram in bigram_inputs]
        
        # Concatenate CNN and bigram features
        x = torch.cat([cnn_out] + bigram_outs, dim=1)
        
        # Dense layers
        x = self.tanh(self.fc1(x))
        x = self.tanh(self.fc2(x))
        x = self.fc3(x)
        return x

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on {device}")

# 10-fold stratified cross-validation
kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
acc_k_fold = []
fold = 0

for train_idx, test_idx in kf.split(sequences, labels):
    fold += 1
    print(f"Fold {fold}:")

    # Split data
    X_train = matrixdata[train_idx]
    X_test = matrixdata[test_idx]
    Y_train = foldlabels[train_idx]
    Y_test = foldlabels[test_idx]
    X_biGram0_train = biGram0[train_idx]
    X_biGram0_test = biGram0[test_idx]
    X_biGram1_train = biGram1[train_idx]
    X_biGram1_test = biGram1[test_idx]
    X_biGram2_train = biGram2[train_idx]
    X_biGram2_test = biGram2[test_idx]
    X_biGram3_train = biGram3[train_idx]
    X_biGram3_test = biGram3[test_idx]
    X_biGram4_train = biGram4[train_idx]
    X_biGram4_test = biGram4[test_idx]
    X_biGram5_train = biGram5[train_idx]
    X_biGram5_test = biGram5[test_idx]

    # Log train/test shapes (matching TensorFlow)
    print(f"  X_train shape: {X_train.shape}")
    print(f"  Y_train shape: {Y_train.shape}")
    print(f"  X_biGram0_Train shape: {X_biGram0_train.shape}")

    # Convert to tensors
    X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
    X_test = torch.tensor(X_test, dtype=torch.float32).to(device)
    Y_train = torch.tensor(Y_train, dtype=torch.float32).to(device)
    Y_test = torch.tensor(Y_test, dtype=torch.float32).to(device)
    bigram_train = [
        torch.tensor(X_biGram0_train, dtype=torch.float32).to(device),
        torch.tensor(X_biGram1_train, dtype=torch.float32).to(device),
        torch.tensor(X_biGram2_train, dtype=torch.float32).to(device),
        torch.tensor(X_biGram3_train, dtype=torch.float32).to(device),
        torch.tensor(X_biGram4_train, dtype=torch.float32).to(device),
        torch.tensor(X_biGram5_train, dtype=torch.float32).to(device)
    ]
    bigram_test = [
        torch.tensor(X_biGram0_test, dtype=torch.float32).to(device),
        torch.tensor(X_biGram1_test, dtype=torch.float32).to(device),
        torch.tensor(X_biGram2_test, dtype=torch.float32).to(device),
        torch.tensor(X_biGram3_test, dtype=torch.float32).to(device),
        torch.tensor(X_biGram4_test, dtype=torch.float32).to(device),
        torch.tensor(X_biGram5_test, dtype=torch.float32).to(device)
    ]

    # Create datasets and data loaders (matching TensorFlow's tf.data.Dataset)
    train_tensors = [X_train] + bigram_train + [Y_train]
    test_tensors = [X_test] + bigram_test + [Y_test]
    train_dataset = torch.utils.data.TensorDataset(*train_tensors)
    test_dataset = torch.utils.data.TensorDataset(*test_tensors)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Model setup
    bigram_shapes = [X_biGram0_train.shape, X_biGram1_train.shape, X_biGram2_train.shape,
                     X_biGram3_train.shape, X_biGram4_train.shape, X_biGram5_train.shape]
    model = SXGbgFoldModel(num_classes=num_classes, bigram_shapes=bigram_shapes).to(device)
    criterion = nn.CrossEntropyLoss()  # Categorical cross-entropy

    # Optimizer with L2 regularization only on fc3 weights
    params_with_l2 = [{'params': model.fc3.weight, 'weight_decay': weight_decay},
                      {'params': model.fc3.bias, 'weight_decay': 0.0}]
    params_without_l2 = [{'params': p, 'weight_decay': 0.0} for p in [model.conv1.parameters(), model.fc1.parameters(), model.fc2.parameters()]]
    optimizer = optim.Adam(params_with_l2 + params_without_l2, lr=learning_rate)

    # Early stopping setup
    best_val_acc = 0.0
    patience_counter = 0
    best_model_state = None

    # Training loop
    try:
        for epoch in tqdm(range(max_epochs), desc=f"Fold-{fold}"):
            model.train()
            for batch in train_loader:
                cnn_input = batch[0]
                bigram_inputs = batch[1:-1]
                labels_batch = batch[-1].argmax(dim=1)  # Convert one-hot to class indices
                optimizer.zero_grad()
                outputs = model(cnn_input, bigram_inputs)
                loss = criterion(outputs, labels_batch)
                loss.backward()
                optimizer.step()

            # Validation
            model.eval()
            correct = 0
            total = 0
            val_loss = 0.0
            num_batches = 0
            with torch.no_grad():
                for batch in test_loader:
                    cnn_input = batch[0]
                    bigram_inputs = batch[1:-1]
                    labels_batch = batch[-1].argmax(dim=1)
                    outputs = model(cnn_input, bigram_inputs)
                    loss = criterion(outputs, labels_batch)
                    val_loss += loss.item()
                    num_batches += 1
                    _, predicted = torch.max(outputs, 1)
                    total += labels_batch.size(0)
                    correct += (predicted == labels_batch).sum().item()
            val_acc = correct / total
            val_loss = val_loss / num_batches  # Average loss over batches

            # Early stopping (monitor val_accuracy, patience=50)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = model.state_dict()
                patience_counter = 0
            else:
                patience_counter += 1
            if patience_counter >= patience:
                break

    except Exception as e:
        print(f"Training failed for fold {fold}: {e}")
        continue

    # Evaluate best model
    model.load_state_dict(best_model_state)
    model.eval()
    correct = 0
    total = 0
    val_loss = 0.0
    num_batches = 0
    pred_scores = []
    with torch.no_grad():
        for batch in test_loader:
            cnn_input = batch[0]
            bigram_inputs = batch[1:-1]
            labels_batch = batch[-1].argmax(dim=1)
            outputs = model(cnn_input, bigram_inputs)
            loss = criterion(outputs, labels_batch)
            val_loss += loss.item()
            num_batches += 1
            _, predicted = torch.max(outputs, 1)
            total += labels_batch.size(0)
            correct += (predicted == labels_batch).sum().item()
            pred_scores.append(outputs.cpu().numpy())
    val_acc = correct / total
    val_loss = val_loss / num_batches  # Average loss over batches
    acc_k_fold.append(val_acc)

    # Print fold results (matching TensorFlow output format)
    print(f"Fold-{fold}: [loss: {val_loss:.4f}, accuracy: {val_acc:.4f}]")
    pred_scores = np.concatenate(pred_scores, axis=0)
    print(f"pred_scores shape = {pred_scores.shape}")

# Print final results (matching TensorFlow output)
resdata = f"Class Features = {clsfeature} -- 10-cross fold accuracy of Protein {predtype} Prediction of {dataset} using {rawdata} is : {np.mean(acc_k_fold)}\n"
print(resdata)
print("10 Fold Accuracies:", acc_k_fold)
print("# of Labels:", num_classes)
print("# of Labels:", foldlabels.shape[1])
print("hybrid_features count:", model._get_cnn_output_size() + sum([shape[1] * shape[2] for shape in bigram_shapes]))