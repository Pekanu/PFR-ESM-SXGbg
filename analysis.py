import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from collections import Counter
from helper import DD_PATH, EDD_PATH, TG_PATH, SCOPE_PATH

# Function to read sequences and labels from text file
def read_sequences_txt(file_path):
    sequences = []
    labels = []
    delimiter = " " if file_path == EDD_PATH else "\t"  # EDD has different delimiter
    try:
        with open(file_path, 'r') as f:
            for line in f:
                parts = line.strip().split(delimiter)
                if len(parts) >= 2:
                    sequences.append(parts[1])
                    labels.append(parts[0])  # First column is the label
    except FileNotFoundError:
        print(f"File not found: {file_path}")
    return sequences, labels

# Function to read sequences and labels from CSV (SCOPe)
def read_sequences_csv(file_path):
    try:
        df = pd.read_csv(file_path)
        return df['sequence'].tolist(), df['fold'].tolist()
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return [], []

# Create output directory
output_dir = 'experiments/analysis'
os.makedirs(output_dir, exist_ok=True)

# Read sequences and labels
dd_sequences, dd_labels = read_sequences_txt(DD_PATH)
edd_sequences, edd_labels = read_sequences_txt(EDD_PATH)
tg_sequences, tg_labels = read_sequences_txt(TG_PATH)
scope_sequences, scope_labels = read_sequences_csv(SCOPE_PATH)

# Compute sequence lengths
dd_lengths = [len(seq) for seq in dd_sequences]
edd_lengths = [len(seq) for seq in edd_sequences]
tg_lengths = [len(seq) for seq in tg_sequences]
scope_lengths = [len(seq) for seq in scope_sequences]

# Plot sequence length distributions
plt.figure(figsize=(12, 8))
datasets = [
    (dd_lengths, 'DD', 'blue'),
    (edd_lengths, 'EDD', 'green'),
    (tg_lengths, 'TG', 'red'),
    (scope_lengths, 'SCOPe', 'purple')
]

for i, (lengths, name, color) in enumerate(datasets, 1):
    plt.subplot(2, 2, i)
    sns.histplot(lengths, bins=30, color=color, kde=True)
    plt.title(f'{name} Sequence Length Distribution')
    plt.xlabel('Sequence Length')
    plt.ylabel('Frequency')
    plt.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'sequence_length_distributions.png'), dpi=150, bbox_inches='tight')
plt.close()

# Sequence length statistics
for lengths, name in zip([dd_lengths, edd_lengths, tg_lengths, scope_lengths], ['DD', 'EDD', 'TG', 'SCOPe']):
    if lengths:
        total_sequences = len(lengths)
        above_200 = len([l for l in lengths if l > 200])
        above_400 = len([l for l in lengths if l > 400])
        print(f"{name} Sequence Length Statistics:")
        print(f"Number of sequences: {total_sequences}")
        print(f"Mean length: {np.mean(lengths):.2f}")
        print(f"Median length: {np.median(lengths):.2f}")
        print(f"Min length: {np.min(lengths)}")
        print(f"Max length: {np.max(lengths)}")
        print(f"Standard deviation: {np.std(lengths):.2f}")
        print(f"No. of Sequences above 200 length: {above_200}")
        print(f"% Sequences above 200 length: {(above_200 / total_sequences * 100):.2f}%")
        print(f"No. of Sequences above 400 length: {above_400}")
        print(f"% Sequences above 400 length: {(above_400 / total_sequences * 100):.2f}%\n")
    else:
        print(f"\n{name}: No sequences found.")

# Plot label distributions and compute imbalance
for labels, name in zip([dd_labels, edd_labels, tg_labels, scope_labels], ['DD', 'EDD', 'TG', 'SCOPe']):
    if labels:
        # Count label frequencies
        label_counts = Counter(labels)
        unique_labels = len(label_counts)
        counts = list(label_counts.values())
        max_count = max(counts)
        min_count = min(counts) if min(counts) > 0 else 1  # Avoid division by zero
        imbalance_ratio = max_count / min_count

        # Plot label distribution
        plt.figure(figsize=(10, 6))
        sns.histplot(labels, bins=min(unique_labels, 50), color=datasets[[n for n, d in enumerate(datasets) if d[1] == name][0]][2])
        plt.title(f'{name} Label Distribution')
        plt.xlabel('Label')
        plt.ylabel('Frequency')
        plt.xticks(rotation=45, ha='right')  # Rotate labels for readability
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{name.lower()}_label_distribution.png'), dpi=150, bbox_inches='tight')
        plt.close()

        # Print label statistics
        print(f"{name} Label Statistics:")
        print(f"Number of unique labels: {unique_labels}")
        print(f"Most frequent label count: {max_count}")
        print(f"Least frequent label count: {min_count}")
        print(f"Imbalance ratio (max/min): {imbalance_ratio:.2f}\n")
    else:
        print(f"\n{name}: No labels found.")
        
# SCOPe Class Distribution Table
if scope_labels:
    # Count samples per class
    scope_class_counts = Counter(scope_labels)
    # Create sorted list of (class, count) tuples
    sorted_class_counts = sorted(scope_class_counts.items(), key=lambda x: x[1])
    # Create DataFrame for table
    class_df = pd.DataFrame(sorted_class_counts, columns=['Class (Fold)', 'Number of Samples'])
    # Save to CSV
    class_df.to_csv(os.path.join(output_dir, 'scope_class_distribution.csv'), index=False)
    print("\nSCOPe Class Distribution (Sorted by Number of Samples) saved to CSV.")
else:
    print("\nSCOPe: No class labels found.")