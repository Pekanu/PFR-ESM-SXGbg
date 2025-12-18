import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import StratifiedShuffleSplit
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
from helper import plot_roc_curve, plot_loss_curves, set_seeds, Logger, SXGbgFoldModel
import logging

dataset = "scope"
set_seeds(0)
sequence_lengths = [150, 200, 250, 300]

for seqlen in sequence_lengths:
    default_config = {
        'dataset': dataset,
        'model': 'SXGbg-Fold',
        'clsfeature': False,
        'use_cnn': True,
        'use_skipgram': False,
        'rawdata': 'hmm',
        'predtype': 'Fold',
        'seqlen': seqlen,
        'no_filters1': 4,
        'learning_rate': 0.001,
        'batch_size': 64,
        'patience': 10,
        'max_epochs': 500,
        'weight_decay': 0.01
    }

    base_dir = 'experiments/ablation'
    model_name = default_config['model'] + "_only_cnn"
    experiment_name = f"{model_name}-ablation-seqlen{seqlen}"
    exp_dir = os.path.join(base_dir, experiment_name)
    train_dir = os.path.join(exp_dir, 'train')
    test_avg_dir = os.path.join(exp_dir, 'test_average')

    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_avg_dir, exist_ok=True)
    random_states = [42, 123, 456, 789, 1010]
    for rs in random_states:
        rs_dir = os.path.join(train_dir, str(rs))
        os.makedirs(os.path.join(rs_dir, 'val', 'figures'), exist_ok=True)
        os.makedirs(os.path.join(rs_dir, 'test', 'figures'), exist_ok=True)

    log_file = os.path.join(exp_dir, 'output.txt')
    logger = Logger(log_file)

    config_path = os.path.join(exp_dir, 'config.yaml')
    if os.path.exists(config_path):
        use_existing = input(f"Existing {config_path} found for seqlen={seqlen}. Do you want to use it? [Y/N]: ")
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

    clsfeature = config['clsfeature']
    use_cnn = config.get('use_cnn', True)
    use_skipgram = config.get('use_skipgram', False)
    rawdata = config['rawdata']
    predtype = config['predtype']
    seqlen = config['seqlen']
    no_filters1 = config['no_filters1']
    learning_rate = config['learning_rate']
    batch_size = config['batch_size']
    patience = config['patience']
    max_epochs = config['max_epochs']
    weight_decay = config['weight_decay']

    existing_experiment = mlflow.get_experiment_by_name(experiment_name)
    if existing_experiment is not None:
        experiment_id = existing_experiment.experiment_id
        overwrite_exp = input(f"DO YOU WANT TO OVERWRITE EXISTING {experiment_name}? [Y/N]: ")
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

    filelist = glob.glob(f'../data/{dataset}/{rawdata}/*.txt')

    if dataset == "scope":
        label_for_seq = pd.read_csv("./astral_2_08_final.csv")
    else:
        label_for_seq = p.load_labels(f'../data/{dataset}_{predtype}_labels.txt')

    for i in range(0, len(filelist)):
        if rawdata == 'hmm':
            seq_hmm, prob_hmm, extras_hmm = p.parse_hmm(filelist[i])
            tempseq = seq_hmm.upper()
            seq.append(tempseq)
            if dataset == "scope":
                labels.append(label_for_seq.loc[label_for_seq["sequence"] == tempseq]["fold"].values[0])
            else:
                labels.append(label_for_seq[seq_hmm.upper()])
            if use_skipgram:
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
        else:
            seq_pssm, prob_pssm, lprob_pssm, extra_pssm = p.parse_pssm(filelist[i])
            tempseq = seq_pssm.upper()
            seq.append(tempseq)
            labels.append(label_for_seq[seq_pssm.upper()])
            if use_skipgram:
                if clsfeature:
                    biGram_features0.append(((np.append((bigram_features0(prob_pssm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
                    biGram_features1.append(((np.append((bigram_features1(prob_pssm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
                    biGram_features2.append(((np.append((bigram_features2(prob_pssm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
                    biGram_features3.append(((np.append((bigram_features3(prob_pssm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
                    biGram_features4.append(((np.append((bigram_features4(prob_pssm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
                    biGram_features5.append(((np.append((bigram_features5(prob_pssm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
                else:
                    biGram_features0.append(bigram_features0(prob_pssm))
                    biGram_features1.append(bigram_features1(prob_pssm))
                    biGram_features2.append(bigram_features2(prob_pssm))
                    biGram_features3.append(bigram_features3(prob_pssm))
                    biGram_features4.append(bigram_features4(prob_pssm))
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
    if use_skipgram:
        biGram0 = np.array(biGram_features0)
        biGram1 = np.array(biGram_features1)
        biGram2 = np.array(biGram_features2)
        biGram3 = np.array(biGram_features3)
        biGram4 = np.array(biGram_features4)
        biGram5 = np.array(biGram_features5)
    else:
        biGram0 = biGram1 = biGram2 = biGram3 = biGram4 = biGram5 = None
    hmm = np.array(hmm)
    pssm = np.array(pssm)

    if rawdata == 'hmm':
        matrixdata = hmm
    else:
        matrixdata = pssm

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.print(f"Using device: {device}")

    with mlflow.start_run(run_name="train-val-test") as parent_run:
        for key, value in config.items():
            mlflow.log_param(key, value)
        mlflow.set_tag("run_type", "parent_train_val_test")
        mlflow.set_tag("dataset", dataset)
        mlflow.set_tag("model", model_name)

        acc_val_rs = []
        acc_test_rs = []
        epochs_per_rs = []
        rs_results = []

        for rs in random_states:
            logger.print(f"Training Random State-{rs} for seqlen={seqlen}...")
            
            with mlflow.start_run(run_name=f"random_state-{rs}", nested=True) as rs_run:
                mlflow.set_tag("random_state", rs)
                mlflow.set_tag("run_type", "random_state")
                mlflow.set_tag("dataset", dataset)
                mlflow.set_tag("model", model_name)
                
                if isinstance(labels, torch.Tensor):
                    labels = labels.cpu().numpy()
                
                splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=rs)
                train_val_idx, test_idx = next(splitter.split(sequences, labels))
                
                train_val_labels = labels[train_val_idx]
                train_val_seq = sequences[train_val_idx]
                splitter_val = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=rs)
                train_idx, val_idx = next(splitter_val.split(train_val_seq, train_val_labels))
                
                train_idx = train_val_idx[train_idx]
                val_idx = train_val_idx[val_idx]
                
                X_train = matrixdata[train_idx]
                X_val = matrixdata[val_idx]
                X_test = matrixdata[test_idx]
                Y_train = foldlabels[train_idx]
                Y_val = foldlabels[val_idx]
                Y_test = foldlabels[test_idx]
                seq_train = sequences[train_idx]
                labels_train = labels[train_idx]
                
                if use_skipgram:
                    X_biGram0_train = biGram0[train_idx]
                    X_biGram0_val = biGram0[val_idx]
                    X_biGram0_test = biGram0[test_idx]
                    X_biGram1_train = biGram1[train_idx]
                    X_biGram1_val = biGram1[val_idx]
                    X_biGram1_test = biGram1[test_idx]
                    X_biGram2_train = biGram2[train_idx]
                    X_biGram2_val = biGram2[val_idx]
                    X_biGram2_test = biGram2[test_idx]
                    X_biGram3_train = biGram3[train_idx]
                    X_biGram3_val = biGram3[val_idx]
                    X_biGram3_test = biGram3[test_idx]
                    X_biGram4_train = biGram4[train_idx]
                    X_biGram4_val = biGram4[val_idx]
                    X_biGram4_test = biGram4[test_idx]
                    X_biGram5_train = biGram5[train_idx]
                    X_biGram5_val = biGram5[val_idx]
                    X_biGram5_test = biGram5[test_idx]
                else:
                    X_biGram0_train = X_biGram0_val = X_biGram0_test = None
                    X_biGram1_train = X_biGram1_val = X_biGram1_test = None
                    X_biGram2_train = X_biGram2_val = X_biGram2_test = None
                    X_biGram3_train = X_biGram3_val = X_biGram3_test = None
                    X_biGram4_train = X_biGram4_val = X_biGram4_test = None
                    X_biGram5_train = X_biGram5_val = X_biGram5_test = None
                
                class_counts = Counter(labels_train)
                class_weights = {i: len(labels_train) / (num_classes * count) for i, count in class_counts.items()}
                weights = np.array([class_weights.get(i, 1.0) for i in range(num_classes)])
                weights = weights / weights.sum() * num_classes
                class_weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)
                
                X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
                X_val = torch.tensor(X_val, dtype=torch.float32).to(device)
                X_test = torch.tensor(X_test, dtype=torch.float32).to(device)
                Y_train = torch.tensor(Y_train, dtype=torch.float32).to(device)
                Y_val = torch.tensor(Y_val, dtype=torch.float32).to(device)
                Y_test = torch.tensor(Y_test, dtype=torch.float32).to(device)
                
                if use_skipgram:
                    bigram_train = [
                        torch.tensor(X_biGram0_train, dtype=torch.float32).to(device),
                        torch.tensor(X_biGram1_train, dtype=torch.float32).to(device),
                        torch.tensor(X_biGram2_train, dtype=torch.float32).to(device),
                        torch.tensor(X_biGram3_train, dtype=torch.float32).to(device),
                        torch.tensor(X_biGram4_train, dtype=torch.float32).to(device),
                        torch.tensor(X_biGram5_train, dtype=torch.float32).to(device)
                    ]
                    bigram_val = [
                        torch.tensor(X_biGram0_val, dtype=torch.float32).to(device),
                        torch.tensor(X_biGram1_val, dtype=torch.float32).to(device),
                        torch.tensor(X_biGram2_val, dtype=torch.float32).to(device),
                        torch.tensor(X_biGram3_val, dtype=torch.float32).to(device),
                        torch.tensor(X_biGram4_val, dtype=torch.float32).to(device),
                        torch.tensor(X_biGram5_val, dtype=torch.float32).to(device)
                    ]
                    bigram_test = [
                        torch.tensor(X_biGram0_test, dtype=torch.float32).to(device),
                        torch.tensor(X_biGram1_test, dtype=torch.float32).to(device),
                        torch.tensor(X_biGram2_test, dtype=torch.float32).to(device),
                        torch.tensor(X_biGram3_test, dtype=torch.float32).to(device),
                        torch.tensor(X_biGram4_test, dtype=torch.float32).to(device),
                        torch.tensor(X_biGram5_test, dtype=torch.float32).to(device)
                    ]
                else:
                    bigram_train = []
                    bigram_val = []
                    bigram_test = []
                
                train_tensors = [X_train] + bigram_train + [Y_train]
                val_tensors = [X_val] + bigram_val + [Y_val]
                test_tensors = [X_test] + bigram_test + [Y_test]
                train_dataset = torch.utils.data.TensorDataset(*train_tensors)
                val_dataset = torch.utils.data.TensorDataset(*val_tensors)
                test_dataset = torch.utils.data.TensorDataset(*test_tensors)
                
                train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
                val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1, shuffle=False)
                test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False)
                
                bigram_shapes = [X_biGram0_train.shape, X_biGram1_train.shape, X_biGram2_train.shape,
                                 X_biGram3_train.shape, X_biGram4_train.shape, X_biGram5_train.shape] if use_skipgram else None
                model = SXGbgFoldModel(num_classes=num_classes, seqlen=seqlen, no_filters1=no_filters1,
                                      use_cnn=use_cnn, use_skipgram=use_skipgram, bigram_shapes=bigram_shapes).to(device)
                
                criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
                params_with_l2 = [{'params': model.fc3.weight, 'weight_decay': weight_decay},
                                  {'params': model.fc3.bias, 'weight_decay': 0.0}]
                params_without_l2 = [{'params': p, 'weight_decay': 0.0} for p in [model.conv1.parameters(), model.fc1.parameters(), model.fc2.parameters()]]
                optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
                
                best_val_loss = float('inf')
                patience_counter = 0
                load_file = f"{train_dir}/{rs}/best_model.pth"
                train_losses = []
                val_losses = []
                
                for epoch in tqdm(range(max_epochs), desc=f"Random State-{rs} seqlen={seqlen}"):
                    model.train()
                    epoch_train_loss = 0.0
                    for batch in train_loader:
                        cnn_input = batch[0]
                        bigram_inputs = batch[1:-1] if use_skipgram else None
                        labels_batch = batch[-1].argmax(dim=1)
                        
                        optimizer.zero_grad()
                        outputs = model(cnn_input, bigram_inputs)
                        loss = criterion(outputs, labels_batch)
                        loss.backward()
                        optimizer.step()
                        epoch_train_loss += loss.item()
                    
                    epoch_train_loss /= len(train_loader)
                    train_losses.append(epoch_train_loss)
                    mlflow.log_metric("train_loss", round(epoch_train_loss, 4), step=epoch)
                    
                    model.eval()
                    val_loss = 0.0
                    correct = 0
                    total = 0
                    y_true_val = []
                    y_pred_val = []
                    y_pred_proba_val = []
                    with torch.no_grad():
                        for batch in val_loader:
                            cnn_input = batch[0]
                            bigram_inputs = batch[1:-1] if use_skipgram else None
                            labels_batch = batch[-1].argmax(dim=1)
                            
                            outputs = model(cnn_input, bigram_inputs)
                            val_loss += criterion(outputs, labels_batch).item()
                            _, predicted = torch.max(outputs, 1)
                            total += labels_batch.size(0)
                            correct += (predicted == labels_batch).sum().item()
                            y_true_val.append(labels_batch.cpu().numpy())
                            y_pred_val.append(predicted.cpu().numpy())
                            y_pred_proba_val.append(torch.softmax(outputs, dim=1).cpu().numpy())
                    
                    val_acc = correct / total
                    val_loss /= len(val_loader)
                    val_losses.append(val_loss)
                    mlflow.log_metric("val_loss", round(val_loss * 100, 4), step=epoch)
                    mlflow.log_metric("val_accuracy", round(val_acc * 100, 4), step=epoch)
                    
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        # torch.save(model.state_dict(), load_file)
                        patience_counter = 0
                    else:
                        patience_counter += 1
                    
                    if patience_counter >= patience:
                        logger.print(f"Early stopping at epoch {epoch+1}")
                        epochs_per_rs.append(epoch + 1)
                        break
                else:
                    epochs_per_rs.append(max_epochs)
                
                plot_loss_curves(train_losses, val_losses, f"{train_dir}/{rs}/val/figures/loss_curve.png")
                mlflow.log_artifact(f"{train_dir}/{rs}/val/figures/loss_curve.png")
                
                model.eval()
                y_true_val = []
                y_pred_val = []
                y_pred_proba_val = []
                val_loss = 0.0
                correct = 0
                total = 0
                with torch.no_grad():
                    for batch in val_loader:
                        cnn_input = batch[0]
                        bigram_inputs = batch[1:-1] if use_skipgram else None
                        labels_batch = batch[-1].argmax(dim=1)
                        
                        outputs = model(cnn_input, bigram_inputs)
                        val_loss += criterion(outputs, labels_batch).item()
                        _, predicted = torch.max(outputs, 1)
                        total += labels_batch.size(0)
                        correct += (predicted == labels_batch).sum().item()
                        y_true_val.append(labels_batch.cpu().numpy())
                        y_pred_val.append(predicted.cpu().numpy())
                        y_pred_proba_val.append(torch.softmax(outputs, dim=1).cpu().numpy())
                
                val_acc = correct / total
                val_loss /= len(val_loader)
                y_true_val = np.concatenate(y_true_val)
                y_pred_val = np.concatenate(y_pred_val)
                y_pred_proba_val = np.concatenate(y_pred_proba_val, axis=0)
                
                unique_classes_val = np.unique(y_true_val)
                if len(unique_classes_val) < y_pred_proba_val.shape[1]:
                    logger.print(f"Random State-{rs}: Filtering val y_pred_proba to match classes in y_true")
                    class_map = {cls: idx for idx, cls in enumerate(unique_classes_val)}
                    y_true_val_mapped = np.array([class_map[cls] for cls in y_true_val])
                    y_pred_val_mapped = np.array([class_map.get(cls, -1) for cls in y_pred_val])
                    y_pred_proba_val_filtered = y_pred_proba_val[:, unique_classes_val]
                else:
                    y_true_val_mapped = y_true_val
                    y_pred_val_mapped = y_pred_val
                    y_pred_proba_val_filtered = y_pred_proba_val
                
                precision_val = precision_score(y_true_val_mapped, y_pred_val_mapped, average='macro', zero_division=0)
                recall_val = recall_score(y_true_val_mapped, y_pred_val_mapped, average='macro', zero_division=0)
                f1_val = f1_score(y_true_val_mapped, y_pred_val_mapped, average='macro', zero_division=0)
                auroc_val = 0.0
                if len(unique_classes_val) > 1:
                    try:
                        auroc_val = roc_auc_score(y_true_val_mapped, y_pred_proba_val_filtered, multi_class='ovr')
                    except ValueError as e:
                        logger.print(f"Random State-{rs}: AUROC computation failed for validation: {e}")
                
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
                mlflow.log_metric("epochs_trained", epochs_per_rs[-1])
                
                val_results = [{
                    'val_loss': val_loss_scaled,
                    'val_accuracy': val_acc_scaled,
                    'precision': precision_val_scaled,
                    'recall': recall_val_scaled,
                    'f1_score': f1_val_scaled,
                    'auroc': auroc_val_scaled,
                    'epochs_trained': epochs_per_rs[-1]
                }]
                val_df = pd.DataFrame(val_results)
                val_df.to_csv(f"{train_dir}/{rs}/val/results.csv", index=False)
                mlflow.log_artifact(f"{train_dir}/{rs}/val/results.csv")
                
                plot_roc_curve(y_true_val_mapped, y_pred_proba_val_filtered, len(unique_classes_val), f"{train_dir}/{rs}/val/figures/roc_curve.png")
                mlflow.log_artifact(f"{train_dir}/{rs}/val/figures/roc_curve.png")
                
                logger.print(f"Random State-{rs} Validation seqlen={seqlen}: [Loss: {val_loss_scaled:.4f}, Accuracy: {val_acc_scaled:.4f}%, Precision: {precision_val_scaled:.4f}%, Recall: {recall_val_scaled:.4f}%, F1: {f1_val_scaled:.4f}%, AUROC: {auroc_val_scaled:.4f}%]")
                
                y_true_test = []
                y_pred_test = []
                y_pred_proba_test = []
                test_loss = 0.0
                correct = 0
                total = 0
                with torch.no_grad():
                    for batch in test_loader:
                        cnn_input = batch[0]
                        bigram_inputs = batch[1:-1] if use_skipgram else None
                        labels_batch = batch[-1].argmax(dim=1)
                        
                        outputs = model(cnn_input, bigram_inputs)
                        test_loss += criterion(outputs, labels_batch).item()
                        _, predicted = torch.max(outputs, 1)
                        total += labels_batch.size(0)
                        correct += (predicted == labels_batch).sum().item()
                        y_true_test.append(labels_batch.cpu().numpy())
                        y_pred_test.append(predicted.cpu().numpy())
                        y_pred_proba_test.append(torch.softmax(outputs, dim=1).cpu().numpy())
                
                test_acc = correct / total
                test_loss /= len(test_loader)
                y_true_test = np.concatenate(y_true_test)
                y_pred_test = np.concatenate(y_pred_test)
                y_pred_proba_test = np.concatenate(y_pred_proba_test, axis=0)
                
                unique_classes_test = np.unique(y_true_test)
                logger.print(f"Random State-{rs}: Unique classes in test y_true: {len(unique_classes_test)}, Model output classes: {y_pred_proba_test.shape[1]}")
                if len(unique_classes_test) < y_pred_proba_test.shape[1]:
                    logger.print(f"Random State-{rs}: Filtering test y_pred_proba to match classes in y_true")
                    class_map = {cls: idx for idx, cls in enumerate(unique_classes_test)}
                    y_true_test_mapped = np.array([class_map[cls] for cls in y_true_test])
                    y_pred_test_mapped = np.array([class_map.get(cls, -1) for cls in y_pred_test])
                    y_pred_proba_test_filtered = y_pred_proba_test[:, unique_classes_test]
                else:
                    y_true_test_mapped = y_true_test
                    y_pred_test_mapped = y_pred_test
                    y_pred_proba_test_filtered = y_pred_proba_test
                
                precision_test = precision_score(y_true_test_mapped, y_pred_test_mapped, average='macro', zero_division=0)
                recall_test = recall_score(y_true_test_mapped, y_pred_test_mapped, average='macro', zero_division=0)
                f1_test = f1_score(y_true_test_mapped, y_pred_test_mapped, average='macro', zero_division=0)
                auroc_test = 0.0
                if len(unique_classes_test) > 1:
                    try:
                        auroc_test = roc_auc_score(y_true_test_mapped, y_pred_proba_test_filtered, multi_class='ovr')
                    except ValueError as e:
                        logger.print(f"Random State-{rs}: AUROC computation failed for test: {e}")
                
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
                
                plot_roc_curve(y_true_test_mapped, y_pred_proba_test_filtered, len(unique_classes_test), f"{train_dir}/{rs}/test/figures/roc_curve.png")
                mlflow.log_artifact(f"{train_dir}/{rs}/test/figures/roc_curve.png")
                
                logger.print(f"Random State-{rs} Test seqlen={seqlen}: [Loss: {test_loss_scaled:.4f}, Accuracy: {test_acc_scaled:.4f}%, Precision: {precision_test_scaled:.4f}%, Recall: {recall_test_scaled:.4f}%, F1: {f1_test_scaled:.4f}%, AUROC: {auroc_test_scaled:.4f}%]")
                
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
                    'epochs_trained': epochs_per_rs[-1]
                })
        
        rs_df = pd.DataFrame(rs_results)
        rs_df.to_csv(f"{train_dir}/results.csv", index=False)
        mlflow.log_artifact(f"{train_dir}/results.csv")
        
        mlflow.log_metric("mean_val_accuracy", round(np.mean(acc_val_rs), 4))
        mlflow.log_metric("mean_test_accuracy", round(np.mean(acc_test_rs), 4))
        mlflow.log_metric("mean_epochs_trained", round(np.mean(epochs_per_rs), 4))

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
        
        logger.print(f"Average Test Results seqlen={seqlen}: [Loss: {avg_test_df.loc[avg_test_df['metric'] == 'test_loss', 'average'].iloc[0]:.4f} ± {avg_test_df.loc[avg_test_df['metric'] == 'test_loss', 'std_dev'].iloc[0]:.4f}, "
                     f"Accuracy: {avg_test_df.loc[avg_test_df['metric'] == 'test_accuracy', 'average'].iloc[0]:.4f}% ± {avg_test_df.loc[avg_test_df['metric'] == 'test_accuracy', 'std_dev'].iloc[0]:.4f}, "
                     f"Precision: {avg_test_df.loc[avg_test_df['metric'] == 'test_precision', 'average'].iloc[0]:.4f}% ± {avg_test_df.loc[avg_test_df['metric'] == 'test_precision', 'std_dev'].iloc[0]:.4f}, "
                     f"Recall: {avg_test_df.loc[avg_test_df['metric'] == 'test_recall', 'average'].iloc[0]:.4f}% ± {avg_test_df.loc[avg_test_df['metric'] == 'test_recall', 'std_dev'].iloc[0]:.4f}, "
                     f"F1: {avg_test_df.loc[avg_test_df['metric'] == 'test_f1_score', 'average'].iloc[0]:.4f}% ± {avg_test_df.loc[avg_test_df['metric'] == 'test_f1_score', 'std_dev'].iloc[0]:.4f}, "
                     f"AUROC: {avg_test_df.loc[avg_test_df['metric'] == 'test_auroc', 'average'].iloc[0]:.4f}% ± {avg_test_df.loc[avg_test_df['metric'] == 'test_auroc', 'std_dev'].iloc[0]:.4f}]")

    resdata = f"Class Features = {clsfeature}, Use CNN = {use_cnn}, Use Skipgram = {use_skipgram} -- 5-random-state accuracy of Protein {predtype} Prediction using {rawdata} for seqlen={seqlen} is :{round(np.mean(acc_test_rs), 4)}%\n"
    logger.print(resdata)
    logger.print(f"5 Random State Validation Accuracies seqlen={seqlen}:", acc_val_rs)
    logger.print(f"5 Random State Test Accuracies seqlen={seqlen}:", acc_test_rs)
    logger.print(f"Epochs per Random State seqlen={seqlen}:", epochs_per_rs)
    logger.print(f"Average Epochs seqlen={seqlen}:", int(np.mean(epochs_per_rs)))