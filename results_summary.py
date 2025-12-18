import os
import pandas as pd
import mlflow
import subprocess
from pathlib import Path

# Define datasets and models
datasets = ['dd', 'edd', 'tg', 'scope']
models = ['SXGbg-Fold', 'ESM-2-Small', 'ESM-2', 'ESMxSXGbg', 'SXGbg-Fold-only-skipgram']

# Base directory for experiments
base_dir = 'experiments'
output_dir = os.path.join(base_dir, 'results-summary')
os.makedirs(output_dir, exist_ok=True)

# Initialize summary DataFrame
summary_data = []

# Read results from each dataset and model
for dataset in datasets:
    for model in models:
        results_path = os.path.join(base_dir, dataset, model, 'test_average', 'results.csv')
        if os.path.exists(results_path):
            df = pd.read_csv(results_path)
            # Create a dictionary for this dataset-model pair
            result_dict = {'dataset': dataset, 'model': model}
            for _, row in df.iterrows():
                metric = row['metric']
                result_dict[f"{metric}_average"] = row['average']
                result_dict[f"{metric}_std_dev"] = row['std_dev']
            summary_data.append(result_dict)
        else:
            print(f"Warning: {results_path} not found.")

# Convert to DataFrame
summary_df = pd.DataFrame(summary_data)

# Reorder columns for clarity
columns = ['dataset', 'model'] + [
    f"{metric}_{stat}" 
    for metric in ['test_loss', 'test_accuracy', 'test_precision', 'test_recall', 'test_f1_score', 'test_auroc']
    for stat in ['average', 'std_dev']
]
summary_df = summary_df[columns]

# Save summary to CSV
output_path = os.path.join(output_dir, 'summary.csv')
summary_df.to_csv(output_path, index=False)
print(f"Summary saved to {output_path}")

# Set up MLflow experiment
experiment_name = "results-summary"
existing_experiment = mlflow.get_experiment_by_name(experiment_name)
if existing_experiment is not None:
    experiment_id = existing_experiment.experiment_id
    overwrite_exp = input(f"DO YOU WANT TO OVERWRITE EXISTING {experiment_name}? [Y/N]: ")
    if overwrite_exp.lower() == 'y':
        print(f"Overwriting existing MLflow experiment: {experiment_name}")
        mlflow.delete_experiment(experiment_id)
        subprocess.run(["mlflow", "gc", "--experiment-ids", experiment_id], check=True)
    else:
        print("Exiting: User chose not to overwrite existing experiment.")
        exit()

mlflow.create_experiment(experiment_name)
mlflow.set_experiment(experiment_name)

# Log summary to MLflow
with mlflow.start_run(run_name="summary"):
    mlflow.set_tag("run_type", "summary")
    mlflow.set_tag("purpose", "Summarize test results across datasets and models")
    
    # Log each dataset-model pair as a separate set of metrics
    for _, row in summary_df.iterrows():
        with mlflow.start_run(run_name=f"{row['dataset']}_{row['model']}", nested=True):
            mlflow.set_tag("dataset", row['dataset'])
            mlflow.set_tag("model", row['model'])
            for metric in ['test_loss', 'test_accuracy', 'test_precision', 'test_recall', 'test_f1_score', 'test_auroc']:
                mlflow.log_metric(f"{metric}_average", row[f"{metric}_average"])
                mlflow.log_metric(f"{metric}_std_dev", row[f"{metric}_std_dev"])
    
    # Log the summary CSV as an artifact
    mlflow.log_artifact(output_path)

print("MLflow experiment 'results-summary' created and results logged.")