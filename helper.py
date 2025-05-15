import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, confusion_matrix, roc_auc_score
import torch
import logging
import os

DD_PATH = "./data/dd_Fold_labels.txt"
EDD_PATH = "./data/edd_Fold_labels.txt"
TG_PATH = "./data/tg_Fold_labels.txt"
SCOPE_PATH = "./astral_2_08_final.csv"

def plot_roc_curve(y_true, y_pred_proba, num_classes, save_path):
    """
    Plot ROC curves for each class and macro-average, and save to file.

    Args:
        y_true (np.ndarray): True class labels.
        y_pred_proba (np.ndarray): Predicted probabilities for each class.
        num_classes (int): Number of classes.
        save_path (str): Path to save the ROC curve plot.
    """
    plt.figure(figsize=(10, 8))
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba[:, i], pos_label=i)
        plt.plot(fpr, tpr, label=f'Class {i} (AUC = {roc_auc_score(y_true == i, y_pred_proba[:, i]):.2f})')
    
    # Macro-average ROC
    fpr, tpr, _ = roc_curve(y_true.ravel(), y_pred_proba.ravel())
    plt.plot(fpr, tpr, label=f'Macro-average (AUC = {roc_auc_score(y_true, y_pred_proba, multi_class="ovr"):.2f})', linestyle='--')
    
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc='best')
    plt.savefig(save_path)
    plt.close()

def plot_confusion_matrix(y_true, y_pred, num_classes, save_path):
    """
    Plot normalized confusion matrix and save to file.

    Args:
        y_true (np.ndarray): True class labels.
        y_pred (np.ndarray): Predicted class labels.
        num_classes (int): Number of classes.
        save_path (str): Path to save the confusion matrix plot.
    """
    cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_normalized, annot=False, cmap='Blues', xticklabels=range(num_classes), yticklabels=range(num_classes))
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Normalized Confusion Matrix')
    plt.savefig(save_path)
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
    
# Helper functions (not in provided helper.py, adapted from esm.ipynb)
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