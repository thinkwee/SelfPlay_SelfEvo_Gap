#!/usr/bin/env python3
"""
Script to run epiplexity calculations for all combinations of Qwen2.5 models and data types.
Distributes jobs efficiently across 4 GPUs, running multiple jobs per GPU.

Usage:
    python run_all_epiplexity.py [--conda-env ENV_NAME] [--jobs-per-gpu N]
"""

import os
import sys
import subprocess
import time
import argparse
from pathlib import Path
import json

# Configuration
MODELS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct", 
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-14B-Instruct"
]

DATA_TYPES = ["code_f", "code_i", "code_o"]

# All data directories under abs_zero
DATA_DIRS = [
    "14b",
    "14b_coder",
    "3b_coder",
    "7b",
    "7b_coder",
    "qwen3_4b"
]

# Paths (relative to this repo; override the HF cache with the HF_HOME env var)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ABS_ZERO_BASE = os.path.join(BASE_DIR, "epiplexity_data", "abs_zero")
RESULT_DIR = os.path.join(BASE_DIR, "result")
SCRIPT_PATH = os.path.join(BASE_DIR, "epiplexity_mdl.py")
HF_CACHE = os.environ.get("HF_HOME")  # optional; None -> use the default HF cache

# GPU configuration
NUM_GPUS = 4
DEFAULT_JOBS_PER_GPU = 1  # Run 1 job per GPU

def get_model_short_name(model_name):
    """Extract short name from model path"""
    return model_name.split('/')[-1].lower()

def create_output_dir(model_name, data_dir, data_type):
    """Create output directory for a specific model-data combination"""
    model_short = get_model_short_name(model_name)
    output_dir = Path(RESULT_DIR) / f"{model_short}_{data_dir}_{data_type}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return str(output_dir)

def check_results_exist(output_dir):
    """Check if results already exist (look for metrics_history.json)"""
    results_file = Path(output_dir) / "metrics_history.json"
    return results_file.exists()

def run_epiplexity(model_name, data_dir, data_type, gpu_id, python_cmd):
    """Run epiplexity calculation for a specific model-data combination on a specific GPU"""
    output_dir = create_output_dir(model_name, data_dir, data_type)
    data_base_dir = os.path.join(ABS_ZERO_BASE, data_dir)
    
    # Check if results already exist
    if check_results_exist(output_dir):
        print(f"✓ Results already exist for {model_name} + {data_dir} + {data_type}, skipping...")
        return None
    
    model_short = get_model_short_name(model_name)
    wandb_name = f"{model_short}_{data_dir}_{data_type}"
    
    # Set environment variables
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    if HF_CACHE:
        env['HF_HOME'] = HF_CACHE
        env['TRANSFORMERS_CACHE'] = HF_CACHE
    # Suppress OpenBLAS warnings
    env['OPENBLAS_NUM_THREADS'] = '64'
    env['OMP_NUM_THREADS'] = '64'
    
    # Build command
    cmd = [
        python_cmd, SCRIPT_PATH,
        "--model_name", model_name,
        "--data_type", data_type,
        "--data_base_dir", data_base_dir,
        "--output_dir", output_dir
    ]
    
    # Adjust batch size for larger models to avoid OOM
    if "14B" in model_name:
        cmd.extend(["--batch_size", "1", "--grad_accum", "16", "--gradient_checkpointing", "True"])
        env['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
    else:
        cmd.extend(["--batch_size", "4", "--grad_accum", "4"])
    
    print(f"🚀 Starting: {model_name} + {data_dir} + {data_type} on GPU {gpu_id}")
    print(f"   Command: {' '.join(cmd)}")
    print(f"   Output: {output_dir}")
    
    # Create log files with unbuffered writing
    log_dir = Path(RESULT_DIR) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_log = log_dir / f"{model_short}_{data_dir}_{data_type}_gpu{gpu_id}.out"
    stderr_log = log_dir / f"{model_short}_{data_dir}_{data_type}_gpu{gpu_id}.err"
    
    # Run the command with output redirected to log files
    # Use unbuffered mode (buffering=1 for line buffering)
    stdout_f = open(stdout_log, 'w', buffering=1)
    stderr_f = open(stderr_log, 'w', buffering=1)
    
    # Also add PYTHONUNBUFFERED to ensure Python doesn't buffer its output
    env['PYTHONUNBUFFERED'] = '1'
    
    process = subprocess.Popen(
        cmd,
        env=env,
        stdout=stdout_f,
        stderr=stderr_f,
        text=True
    )
    
    return {
        'process': process,
        'model': model_name,
        'data_dir': data_dir,
        'data_type': data_type,
        'gpu_id': gpu_id,
        'output_dir': output_dir,
        'wandb_name': wandb_name,
        'stdout_log': stdout_log,
        'stderr_log': stderr_log,
        'stdout_f': stdout_f,
        'stderr_f': stderr_f
    }

def monitor_jobs(jobs):
    """Monitor running jobs and handle completion"""
    while jobs:
        for job in jobs[:]:  # Iterate over a copy
            process = job['process']
            
            # Check if process has finished
            if process.poll() is not None:
                stdout, stderr = process.communicate()
                
                if process.returncode == 0:
                    print(f"✅ Completed: {job['model']} + {job['data_type']} on GPU {job['gpu_id']}")
                    print(f"   Results saved to: {job['output_dir']}")
                else:
                    print(f"❌ Failed: {job['model']} + {job['data_type']} on GPU {job['gpu_id']}")
                    print(f"   Return code: {process.returncode}")
                    if stderr:
                        print(f"   Error: {stderr[:500]}")  # Print first 500 chars of error
                
                jobs.remove(job)
        
        if jobs:
            time.sleep(5)  # Check every 5 seconds

def main():
    parser = argparse.ArgumentParser(description="Run epiplexity for all Qwen2.5 models and data types")
    parser.add_argument('--conda-env', type=str, default="epiplexity",
                        help='Conda environment name to use (if not specified, uses current python)')
    parser.add_argument('--jobs-per-gpu', type=int, default=DEFAULT_JOBS_PER_GPU,
                        help=f'Number of jobs to run per GPU (default: {DEFAULT_JOBS_PER_GPU}, recommended: 1)')
    args = parser.parse_args()
    
    print("="*80)
    print("Epiplexity Calculation - All Qwen2.5 Models")
    print("="*80)
    print(f"Models: {len(MODELS)}")
    print(f"Data directories: {len(DATA_DIRS)}")
    print(f"Data types: {len(DATA_TYPES)}")
    print(f"Total combinations: {len(MODELS) * len(DATA_DIRS) * len(DATA_TYPES)}")
    print(f"Available GPUs: {NUM_GPUS}")
    print(f"Jobs per GPU: {args.jobs_per_gpu}")
    print(f"Max parallel jobs: {NUM_GPUS * args.jobs_per_gpu}")
    print("="*80)
    
    # Determine python command based on conda environment
    if args.conda_env:
        # Verify conda environment exists
        result = subprocess.run(['conda', 'env', 'list'], capture_output=True, text=True)
        if args.conda_env not in result.stdout:
            print(f"❌ Conda environment '{args.conda_env}' not found!")
            print("Available environments:")
            print(result.stdout)
            sys.exit(1)
        
        # Get conda python path
        result = subprocess.run(['conda', 'run', '-n', args.conda_env, 'which', 'python'], 
                                capture_output=True, text=True)
        python_cmd = result.stdout.strip()
        print(f"\n🔧 Using conda environment: {args.conda_env}")
        print(f"   Python: {python_cmd}")
    else:
        python_cmd = sys.executable
        print(f"\n🔧 Using current Python: {python_cmd}")
        print("   (Use --conda-env to specify a conda environment)")
    
    # Create result directory
    Path(RESULT_DIR).mkdir(parents=True, exist_ok=True)
    
    # Generate all combinations
    all_tasks = []
    for model in MODELS:
        for data_dir in DATA_DIRS:
            for data_type in DATA_TYPES:
                all_tasks.append((model, data_dir, data_type))
    
    print(f"\n📋 Total tasks to run: {len(all_tasks)}")
    
    # Track running jobs - now we track which GPU slot each job is using
    running_jobs = []
    task_idx = 0
    max_parallel_jobs = NUM_GPUS * args.jobs_per_gpu
    
    # GPU slot tracker: which GPU each job should use (round-robin)
    def get_gpu_for_job_index(job_index):
        return job_index % NUM_GPUS
    
    # Helper to find the next runnable job (skipping completed ones)
    def get_next_job(gpu_id):
        nonlocal task_idx
        while task_idx < len(all_tasks):
            model, data_dir, data_type = all_tasks[task_idx]
            task_idx += 1
            
            job = run_epiplexity(model, data_dir, data_type, gpu_id, python_cmd)
            if job:
                return job
            # If job is None (skipped), loop continues to try next task
        return None

    # Initial launch: fill all GPU slots
    for job_slot in range(max_parallel_jobs):
        gpu_id = get_gpu_for_job_index(job_slot)
        job = get_next_job(gpu_id)
        if job:
            running_jobs.append(job)
    
    print(f"\n🔥 Running {len(running_jobs)} jobs in parallel across {NUM_GPUS} GPUs ({args.jobs_per_gpu} jobs/GPU)...")
    
    # Main loop: as jobs complete, launch new ones
    completed_count = 0
    failed_count = 0
    last_status_time = time.time()
    STATUS_INTERVAL = 60  # Show status every 60 seconds
    
    def show_running_jobs_status():
        """Display current status of all running jobs"""
        print(f"\n📊 Current Status ({len(running_jobs)} jobs running):")
        for job in running_jobs:
            # Try to read last line of log for progress info
            try:
                if job['stdout_log'].exists():
                    with open(job['stdout_log'], 'r') as f:
                        lines = f.readlines()
                        if lines:
                            last_line = lines[-1].strip()
                            # Show last meaningful line (not empty)
                            for line in reversed(lines[-5:]):
                                if line.strip():
                                    last_line = line.strip()
                                    break
                            print(f"  GPU {job['gpu_id']}: {job['model'].split('/')[-1]} + {job['data_dir']} + {job['data_type']}")
                            print(f"    Latest: {last_line[:100]}")  # First 100 chars
            except Exception as e:
                print(f"  GPU {job['gpu_id']}: {job['model'].split('/')[-1]} + {job['data_dir']} + {job['data_type']} (log read error)")
    
    while running_jobs:
        # Show status periodically
        current_time = time.time()
        if current_time - last_status_time > STATUS_INTERVAL:
            show_running_jobs_status()
            last_status_time = current_time
        
        # Check for completed jobs
        for job in running_jobs[:]:
            process = job['process']
            
            if process.poll() is not None:  # Job finished
                # Close log files
                job['stdout_f'].close()
                job['stderr_f'].close()
                
                if process.returncode == 0:
                    completed_count += 1
                    print(f"\n✅ [{completed_count}/{len(all_tasks)}] Completed: {job['model']} + {job['data_dir']} + {job['data_type']} on GPU {job['gpu_id']}")
                    print(f"   Results: {job['output_dir']}")
                else:
                    failed_count += 1
                    print(f"\n❌ [{failed_count} failed] Error: {job['model']} + {job['data_dir']} + {job['data_type']} on GPU {job['gpu_id']}")
                    print(f"   Return code: {process.returncode}")
                    print(f"   Check logs: {job['stderr_log']}")
                    
                    # Print last 20 lines of error log
                    if job['stderr_log'].exists():
                        with open(job['stderr_log'], 'r') as f:
                            lines = f.readlines()
                            if lines:
                                print(f"   Last error lines:")
                                for line in lines[-20:]:
                                    print(f"     {line.rstrip()}")
                
                gpu_id = job['gpu_id']
                running_jobs.remove(job)
                
                # Launch next task on the same GPU if available
                new_job = get_next_job(gpu_id)
                if new_job:
                    running_jobs.append(new_job)
        
        # Sleep briefly before checking again
        if running_jobs:
            time.sleep(10)
    
    print("\n" + "="*80)
    print("🎉 All tasks completed!")
    print("="*80)
    print(f"✅ Completed: {completed_count}")
    print(f"❌ Failed: {failed_count}")
    print(f"\n📁 Results directory: {RESULT_DIR}")
    print(f"📝 Logs directory: {Path(RESULT_DIR) / 'logs'}")
    print(f"\n💡 Useful commands:")
    print(f"   View all logs (newest first):")
    print(f"     ls -lht {Path(RESULT_DIR) / 'logs'}")
    print(f"   Monitor a specific log in real-time:")
    print(f"     tail -f {Path(RESULT_DIR) / 'logs'}/[filename].out")
    print(f"   Check which logs updated recently:")
    print(f"     ls -lt {Path(RESULT_DIR) / 'logs'}/*.out | head -n 5")
    print(f"   Search for errors in all logs:")
    print(f"     grep -r 'Error\\|Exception\\|Failed' {Path(RESULT_DIR) / 'logs'}/*.err")
    print("="*80 + "\n")
    print(f"\nResults saved to: {RESULT_DIR}")
    print(f"Logs saved to: {RESULT_DIR}/logs")
    
    # Summary
    print("\n📊 Summary:")
    for model in MODELS:
        print(f"\n  {get_model_short_name(model)}:")
        for data_dir in DATA_DIRS:
            for data_type in DATA_TYPES:
                output_dir = create_output_dir(model, data_dir, data_type)
                status = "✓" if check_results_exist(output_dir) else "✗"
                print(f"    {status} {data_dir}/{data_type}")

if __name__ == "__main__":
    main()
