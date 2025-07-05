import foundations
import numpy as np
import json
import os
from datetime import datetime
import argparse

NUM_JOBS = 140  # Default, can be overridden via CLI


def generate_params():
    return {
        'batch_size': int(np.random.choice([256, 512, 1024])),
        'n_epochs': int(np.random.choice([20, 15, 25])),
        'pct_start': float(np.random.uniform(0.3, 0.5)),
        'weight_decay': float(np.random.uniform(0.01, 0.3)),
        'dropout': float(np.random.choice([0.75, 0.8, 0.9])),
        'max_lr': float(np.random.uniform(0.00003, 0.00007)),
        'use_lr_scheduler': int(np.random.choice([0, 1])),
        'use_hidden_layer': int(np.random.choice([0, 1])),
        'train_data': 'both',
        'sample_ratio': float(np.random.choice([0.1, 0.25, 0.5, 0.75, 1.0])),
    }


def save_job_params(job_id, params, save_dir="job_configs"):
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(save_dir, f"job_{job_id}_{timestamp}.json")
    with open(path, 'w') as f:
        json.dump(params, f, indent=4)


def run_jobs(num_jobs):
    for job_id in range(num_jobs):
        print(f"📦 Submitting job {job_id + 1}/{num_jobs}")
        params = generate_params()
        save_job_params(job_id, params)
        print("🧪 Hyperparameters:", params)
        foundations.submit(
            scheduler_config='scheduler',
            job_directory='.',
            command='main.py',
            params=params,
            stream_job_logs=False
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Submit multiple hyperparameter search jobs.")
    parser.add_argument('--num_jobs', type=int, default=NUM_JOBS, help="Number of jobs to run")
    args = parser.parse_args()
    
    run_jobs(args.num_jobs)
