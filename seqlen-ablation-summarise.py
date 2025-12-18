import os
import pandas as pd
import mlflow
import subprocess
from tqdm import tqdm

# Define sequence lengths and base directory
sequence_lengths = [150, 200, 250, 300]
base_dir = 'experiments/ablation'
model_name = 'SXGbg-Fold_only_cnn'
output_dir = os.path.join(base_dir, 'seqlen')
output_csv = os.path.join(output_dir, 'seqlen_ablation_summary.csv')
experiment_name = 'seqlen-ablation-summary'

# Metrics to extract
metrics = ['test_accuracy', 'test_precision', 'test_recall', 'test_f1_score', 'test_auroc']

# Create output directory
os.makedirs(output_dir, exist_ok=True)

# MLflow setup
existing_experiment = mlflow.get_experiment_by_name(experiment_name)
if existing_experiment is not None:
    experiment_id = existing_experiment.experiment_id
    overwrite_exp = input(f"Existing MLflow experiment '{experiment_name}' found. Do you want to overwrite it? [Y/N]: ")
    if overwrite_exp.lower() == 'y':
        print(f"Overwriting existing MLflow experiment: {experiment_name}")
        mlflow.delete_experiment(experiment_id)
        subprocess.run(["mlflow", "gc", "--experiment-ids", experiment_id], check=True)
    else:
        print("Exiting: User chose not to overwrite existing experiment.")
        exit()

mlflow.create_experiment(experiment_name)
mlflow.set_experiment(experiment_name)
print(f"Created new MLflow experiment: {experiment_name}")

# Initialize list to store results
all_results = []

# Iterate through sequence lengths
for seqlen in tqdm(sequence_lengths, desc="Processing sequence lengths"):
    # Construct path to test_average results.csv
    exp_dir = os.path.join(base_dir, f"{model_name}-ablation-seqlen{seqlen}", 'test_average')
    results_csv = os.path.join(exp_dir, 'results.csv')
    
    # Check if results.csv exists
    if not os.path.exists(results_csv):
        print(f"Warning: {results_csv} not found for seqlen={seqlen}. Skipping.")
        continue
    
    # Read the results.csv
    df = pd.read_csv(results_csv)
    
    # Filter for desired metrics and extract average and std_dev
    for metric in metrics:
        metric_row = df[df['metric'] == metric]
        if not metric_row.empty:
            all_results.append({
                'seqlen': seqlen,
                'metric': metric,
                'average': round(metric_row['average'].iloc[0], 4),
                'std_dev': round(metric_row['std_dev'].iloc[0], 4)
            })
        else:
            print(f"Warning: Metric {metric} not found in {results_csv} for seqlen={seqlen}.")

# Create DataFrame from results
summary_df = pd.DataFrame(all_results)

# Sort by seqlen and metric for readability
summary_df = summary_df.sort_values(by=['seqlen', 'metric']).reset_index(drop=True)

# Save to CSV
summary_df.to_csv(output_csv, index=False)
print(f"Saved summary to {output_csv}")

# Log to MLflow
with mlflow.start_run(run_name="summary"):
    mlflow.set_tag("run_type", "summary")
    mlflow.set_tag("model", model_name)
    mlflow.log_artifact(output_csv)
    print(f"Logged {output_csv} to MLflow experiment: {experiment_name}")