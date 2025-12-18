import glob
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
import parse_files as p
from helper import SCOPE_PATH, DD_PATH, EDD_PATH, TG_PATH
from warnings import filterwarnings

filterwarnings("ignore")

# Define datasets and their paths
DATASETS = {
    'scope': SCOPE_PATH,
    'dd': DD_PATH,
    'edd': EDD_PATH,
    'tg': TG_PATH
}

# Random states
RANDOM_STATES = [42, 123, 456, 789, 1010]

# Splitting ratios
TRAIN_SIZE = 0.70
VAL_SIZE = 0.10
TEST_SIZE = 0.20

def load_data(dataset, data_path):
    """
    Load sequences and labels for a dataset, matching HMM files with dataset labels.
    Returns sequences, labels, and file paths.
    """
    # Initialize lists
    sequences = []
    labels = []
    file_paths = []

    # Load HMM files
    filelist = sorted(glob.glob(f'../data/{dataset}/hmm/*.txt'))  # Sorted for reproducibility

    # Load label source
    if dataset == "scope":
        label_for_seq = pd.read_csv("./astral_2_08_final.csv")
    else:
        label_for_seq = p.load_labels(f'../data/{dataset}_Fold_labels.txt')

    # Parse HMM files
    for file_path in filelist:
        seq_hmm, prob_hmm, extras_hmm = p.parse_hmm(file_path)
        tempseq = seq_hmm.upper()
        
        # Get label
        if dataset == "scope":
            matching_rows = label_for_seq.loc[label_for_seq["sequence"] == tempseq]
            if len(matching_rows) == 0:
                print(f"Warning: Sequence {tempseq[:20]}... not found in astral_2_08_final.csv")
                continue
            label = matching_rows["fold"].values[0]
        else:
            if tempseq not in label_for_seq:
                print(f"Warning: Sequence {tempseq[:20]}... not found in {dataset}_Fold_labels.txt")
                continue
            label = label_for_seq[tempseq]
        
        sequences.append(tempseq)
        labels.append(label)
        file_paths.append(file_path)

    print(f"Loaded {len(sequences)} sequences for {dataset}")
    return sequences, labels, file_paths

def create_splits(sequences, labels, random_states):
    """
    Create stratified 70-10-20 splits for each random state.
    Returns a DataFrame with sequence, label, and rs_<rs> columns.
    """
    n_samples = len(sequences)
    # Initialize DataFrame with sequences and labels
    df = pd.DataFrame({'sequence': sequences, 'label': labels})

    # Encode labels for stratification
    encoder = LabelEncoder()
    encoded_labels = encoder.fit_transform(labels)

    for rs in random_states:
        # Initialize column
        df[f'rs_{rs}'] = 'train'

        # First split: 20% test
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=rs)
        train_val_idx, test_idx = next(splitter.split(sequences, encoded_labels))
        df.iloc[test_idx, df.columns.get_loc(f'rs_{rs}')] = 'test'

        # Second split: 10% val, 70% train (12.5% of 80% is 10% overall)
        train_val_labels = encoded_labels[train_val_idx]
        train_val_seq = np.array(sequences)[train_val_idx]
        val_relative_size = VAL_SIZE / (TRAIN_SIZE + VAL_SIZE)  # 0.125 of train+val
        splitter_val = StratifiedShuffleSplit(n_splits=1, test_size=val_relative_size, random_state=rs)
        train_idx, val_idx = next(splitter_val.split(train_val_seq, train_val_labels))

        # Map relative indices back to original
        val_idx = train_val_idx[val_idx]
        df.iloc[val_idx, df.columns.get_loc(f'rs_{rs}')] = 'val'

        # Verify split sizes
        split_counts = df[f'rs_{rs}'].value_counts()
        print(f"Random State {rs}: Train={split_counts.get('train', 0)/n_samples:.2%}, "
              f"Val={split_counts.get('val', 0)/n_samples:.2%}, Test={split_counts.get('test', 0)/n_samples:.2%}")

    return df

def main():
    """
    Main function to create split CSVs for each dataset.
    """
    os.makedirs("../data/splits", exist_ok=True)
    for dataset, data_path in DATASETS.items():
        print(f"\nProcessing dataset: {dataset}")
        
        # Load data
        sequences, labels, file_paths = load_data(dataset, data_path)
        if not sequences:
            print(f"No data loaded for {dataset}. Skipping.")
            continue

        # Create splits
        splits_df = create_splits(sequences, labels, RANDOM_STATES)

        # Save CSV
        csv_path = os.path.join("../data/splits", f"{dataset}_splits.csv")
        splits_df.to_csv(csv_path, index=False)
        print(f"Saved splits to {csv_path}")

if __name__ == "__main__":
    main()