import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, confusion_matrix, roc_auc_score
from sklearn.preprocessing import label_binarize
import torch
from torch.utils.data import Dataset
import torch.nn as nn
from transformers import AutoTokenizer
import logging
import os

DD_PATH = "../data/dd_Fold_labels.txt"
EDD_PATH = "../data/edd_Fold_labels.txt"
TG_PATH = "../data/tg_Fold_labels.txt"
SCOPE_PATH = "./astral_2_08_final.csv"
SPLITS_PATH = '../data/splits/'

def plot_roc_curve(y_true, y_pred_proba, num_classes, save_path):
    """
    Plot ROC curves for each class (one-vs-rest) and macro-average, and save to file.

    Args:
        y_true (np.ndarray): True class labels (1D, integer labels).
        y_pred_proba (np.ndarray): Predicted probabilities for each class (2D, shape [n_samples, num_classes]).
        num_classes (int): Number of classes.
        save_path (str): Path to save the ROC curve plot.
    """
    # Binarize y_true for multiclass OvR
    y_true_bin = label_binarize(y_true, classes=range(num_classes))
    
    plt.figure(figsize=(10, 8))
    
    # Compute ROC curve and AUC for each class
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
        auc = roc_auc_score(y_true_bin[:, i], y_pred_proba[:, i])
        plt.plot(fpr, tpr, label=f'Class {i} (AUC = {auc:.2f})')
    
    # Compute macro-average ROC
    fpr_grid = np.linspace(0.0, 1.0, 100)
    mean_tpr = np.zeros_like(fpr_grid)
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
        mean_tpr += np.interp(fpr_grid, fpr, tpr)
    mean_tpr /= num_classes
    macro_auc = roc_auc_score(y_true_bin, y_pred_proba, multi_class='ovr')
    plt.plot(fpr_grid, mean_tpr, label=f'Macro-average (AUC = {macro_auc:.2f})', linestyle='--')
    
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve (One-vs-Rest)')
    plt.legend(loc='best')
    plt.savefig(save_path)
    plt.close()

def plot_confusion_matrix(y_true, y_pred, num_classes, save_path):
    """
    Plot normalized confusion matrix for multiclass data and save to file, if feasible.

    Args:
        y_true (np.ndarray): True class labels (1D, integer labels).
        y_pred (np.ndarray): Predicted class labels (1D, integer labels).
        num_classes (int): Number of classes.
        save_path (str): Path to save the confusion matrix plot.
    """
    # Skip plotting for datasets with too many classes
    if num_classes > 50:
        logging.info(f"Skipping confusion matrix plot for {num_classes} classes (too many for visualization).")
        return
    
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))
    
    # Normalize, handling zero rows
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_normalized = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
    
    # Plot heatmap
    plt.figure(figsize=(15, 15))
    sns.heatmap(
        cm_normalized,
        annot=False,
        cmap='Blues',
        xticklabels=range(num_classes),
        yticklabels=range(num_classes),
        cbar=True,
        square=True
    )
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.title('Normalized Confusion Matrix', fontsize=14)
    plt.tick_params(axis='both', labelsize=6)  # Smaller tick labels
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_loss_curves(train_losses, val_losses, save_path):
    """
    Plot training and validation loss curves and save to file.

    Args:
        train_losses (list): List of training losses per epoch.
        val_losses (list or None): List of validation losses per epoch, or None if not available.
        save_path (str): Path to save the loss curve plot.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss')
    if val_losses is not None:
        plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss Curves')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()
    
def set_seeds(seed=0):
    """Set seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

def save_model(model, optimizer, filepath):
    """Save model and optimizer state."""
    state = {
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(),
    }
    torch.save(state, filepath)

class EarlyStopper:
    """Early stopping based on validation loss."""
    def __init__(self, patience=1, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_validation_loss = np.inf

    def early_stop(self, validation_loss):
        if validation_loss < self.min_validation_loss:
            self.min_validation_loss = validation_loss
            self.counter = 0
            return False
        elif validation_loss > (self.min_validation_loss + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False
    
class Logger:
    def __init__(self, log_file):
        """
        Initialize a logger that writes to both a file and the console.
        
        Args:
            log_file (str): Path to the output log file (e.g., 'output.txt').
        """
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        # Configure logger
        self.logger = logging.getLogger('CustomLogger')
        self.logger.setLevel(logging.INFO)
        
        # Clear any existing handlers to avoid duplicate logs
        self.logger.handlers = []
        
        # File handler for writing to log_file
        file_handler = logging.FileHandler(log_file, mode='w')  # Overwrite file
        file_handler.setLevel(logging.INFO)
        file_formatter = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        file_handler.setFormatter(file_formatter)
        self.logger.addHandler(file_handler)
        
        # Stream handler for console output
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(logging.INFO)
        stream_formatter = logging.Formatter('%(message)s')  # No timestamp in console
        stream_handler.setFormatter(stream_formatter)
        self.logger.addHandler(stream_handler)
    
    def print(self, *args, **kwargs):
        """
        Mimic print() behavior, logging to both file and console.
        
        Args:
            *args: Arguments to print (same as print function).
            **kwargs: Keyword arguments (e.g., sep, end) for print behavior.
        """
        # Convert args to a single string, respecting sep and end
        sep = kwargs.get('sep', ' ')
        end = kwargs.get('end', '\n')
        message = sep.join(str(arg) for arg in args) + end
        # Log the message (strip trailing newline for logger)
        self.logger.info(message.rstrip('\n'))

class ProteinDataset(Dataset):
    def __init__(self, sequences, labels, tokenizer, max_length):
        """
        Initialize the ProteinDataset.
        
        Args:
            sequences (list): List of protein sequences (strings).
            labels (list): List of corresponding fold labels (integers).
            tokenizer: Hugging Face tokenizer (e.g., AutoTokenizer).
            max_length (int): Maximum sequence length for tokenization.
        """
        self.sequences = sequences
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        """
        Return the total number of samples in the dataset.
        """
        return len(self.sequences)

    def __getitem__(self, idx):
        """
        Retrieve a single sample from the dataset.
        
        Args:
            idx (int): Index of the sample to retrieve.
        
        Returns:
            dict: Dictionary containing input_ids, attention_mask, and label.
        """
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

class SXGbgFoldModel(nn.Module):
    """SXGbg-Fold model for protein fold prediction using CNN and/or skipgram features."""
    def __init__(self, num_classes, seqlen, no_filters1, use_cnn, use_skipgram, bigram_shapes=None):
        super(SXGbgFoldModel, self).__init__()
        self.use_cnn = use_cnn
        self.use_skipgram = use_skipgram
        self.seqlen = seqlen
        self.no_filters1 = no_filters1
        self.flatten = nn.Flatten()

        
        if self.use_cnn:
            # CNN branch: Conv2D(4 filters, 5x5, stride=5, padding='same', tanh) + MaxPooling2D(3x3, stride=3, padding='same')
            self.conv1 = nn.Conv2d(1, no_filters1, kernel_size=5, stride=5, padding=2)  # padding=2 for 'same' padding
            self.batchnorm2d = nn.BatchNorm2d(no_filters1)
            self.pool = nn.MaxPool2d(kernel_size=3, stride=3, padding=1)  # padding=1 for 'same' padding
            self.flatten = nn.Flatten()
            self.relu = nn.ReLU()
            cnn_out_size = self._get_cnn_output_size()
        else:
            cnn_out_size = 0
        
        self.bigram_shapes = bigram_shapes if self.use_skipgram else None
        if self.use_skipgram and bigram_shapes:
            bigram_sizes = [shape[1] * shape[2] for shape in bigram_shapes]
            total_input_size = cnn_out_size + sum(bigram_sizes)
        else:
            total_input_size = cnn_out_size
        
        if total_input_size == 0:
            raise ValueError("At least one of use_cnn or use_skipgram must be True")
        
        # Dense layers: 512 (tanh) -> 128 (tanh) -> num_classes (softmax with L2 in training)
        self.fc1 = nn.Linear(total_input_size, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, num_classes)
        
        self.tanh = nn.Tanh()
        
        # Initialize weights to match TensorFlow's Glorot uniform
        if self.use_cnn:
            nn.init.xavier_uniform_(self.conv1.weight)
            nn.init.zeros_(self.conv1.bias)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        nn.init.xavier_uniform_(self.fc3.weight)
        nn.init.zeros_(self.fc3.bias)

    def _get_cnn_output_size(self):
        if not self.use_cnn:
            return 0
        with torch.no_grad():
            x = torch.zeros(1, 1, self.seqlen, 20)
            x = self.conv1(x)
            x = self.pool(x)
            x = self.flatten(x)
            return x.shape[1]

    def forward(self, cnn_input, bigram_inputs=None, return_features=False):
        if self.use_cnn:
            x = cnn_input.unsqueeze(1)  # Add channel: (batch, 1, seqlen, 20)
            x = self.batchnorm2d(self.conv1(x))
            x = self.relu(self.pool(x))
            cnn_out = self.flatten(x)
        else:
            cnn_out = torch.zeros(cnn_input.shape[0], 0).to(cnn_input.device)
        
        if self.use_skipgram and bigram_inputs:
            bigram_outs = [self.flatten(bigram) for bigram in bigram_inputs]
            x = torch.cat([cnn_out] + bigram_outs, dim=1)
        else:
            x = cnn_out
         # Debugging line
        if return_features:
            return x
        
        x = self.tanh(self.fc1(x))
        x = self.tanh(self.fc2(x))  # Capture features after fc2
        x = self.fc3(x)  # No softmax, CrossEntropyLoss handles it
        return x  # Shape: [batch_size, num_classes]

class SimpleDNN(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(SimpleDNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(0.1)
        self.tanh = nn.Tanh()
        
        nn.init.kaiming_uniform_(self.fc1.weight, nonlinearity="tanh")
        nn.init.kaiming_uniform_(self.fc2.weight, nonlinearity="tanh")

    def forward(self, x):
        x = self.tanh(self.fc1(x))
        x = self.dropout(x)
        x = self.tanh(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

class AttentionModel(nn.Module):
    def __init__(self, num_classes, seqlen=200, embed_dim=20, num_heads=4, hidden_dim=64):
        super(AttentionModel, self).__init__()
        self.seqlen = seqlen
        self.embed_dim = embed_dim
        
        # Project the HMM profiles to a higher-dimensional space for better representation
        self.projection = nn.Linear(embed_dim, hidden_dim)
        
        # Multihead attention to focus on important positions
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        
        # Pooling to reduce sequence length to a single vector
        self.pool = nn.AdaptiveAvgPool1d(1)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, hmm_input):
        # hmm_input: [batch, seqlen, embed_dim] = [batch, 200, 20]
        x = self.projection(hmm_input)  # [batch, 200, hidden_dim]
        
        # Apply self-attention
        attn_output, _ = self.attention(x, x, x)  # [batch, 200, hidden_dim]
        
        # Pool across the sequence dimension
        attn_output = attn_output.transpose(1, 2)  # [batch, hidden_dim, 200]
        pooled = self.pool(attn_output).squeeze(2)  # [batch, hidden_dim]
        
        # Classify
        output = self.classifier(pooled)  # [batch, num_classes]
        return output