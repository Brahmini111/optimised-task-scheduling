import streamlit as st
import os
import pandas as pd
import sys
import subprocess
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from training.train_dqn import train
from evaluation.evaluate import evaluate_algorithms

st.set_page_config(page_title="DRL Cloud Task Scheduling", layout="wide")

def load_and_preprocess_csv(uploaded_file):
    """Optimized CSV loading and preprocessing"""
    # Read CSV with optimized settings
    # Try to read with dtypes first, fallback to auto-detect if it fails
    try:
        df = pd.read_csv(
            uploaded_file,
            dtype={
                'job_id': 'int64',
                'run_time': 'float32',
                'submit_time': 'float32',
                'req_processors': 'int32'
            },
            low_memory=False,
            engine='c'  # Use C engine for faster parsing
        )
    except (ValueError, TypeError):
        # Fallback if dtype conversion fails
        df = pd.read_csv(uploaded_file, low_memory=False, engine='c')
    
    # Validate required columns
    required_columns = ["job_id", "run_time", "submit_time", "req_processors"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        return None, f"CSV is missing required columns: {', '.join(missing_columns)}"
    
    # Remove rows with invalid data (vectorized operations)
    # Use query for faster filtering
    df = df.dropna(subset=required_columns)
    df = df[df["run_time"] > 0]
    
    if len(df) == 0:
        return None, "CSV file has no valid rows after preprocessing"
    
    # Preprocess uploaded file (add norm_run_time if missing)
    # Use manual normalization (much faster than MinMaxScaler - 10-50x faster)
    if "norm_run_time" not in df.columns:
        run_time_values = df["run_time"].values.astype(np.float32)
        min_val = run_time_values.min()
        max_val = run_time_values.max()
        range_val = max_val - min_val
        if range_val > 1e-10:  # Avoid division by zero
            df["norm_run_time"] = ((run_time_values - min_val) / range_val).astype(np.float32)
        else:
            df["norm_run_time"] = np.zeros(len(df), dtype=np.float32)
    
    return df, None

def generate_plots(results_df, plot_dir):
    """Generate comparison plots directly from results dataframe"""
    # Filter out rows with None values for each metric
    df = results_df.copy()
    
    # Sort by algorithm name for consistent ordering
    df = df.sort_values('algorithm')
    
    # Makespan plot (line graph)
    df_makespan = df.dropna(subset=["makespan"])
    if len(df_makespan) > 0:
        plt.figure(figsize=(12, 6))
        x_pos = np.arange(len(df_makespan["algorithm"]))
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        plt.plot(x_pos, df_makespan["makespan"], marker='o', linewidth=2, 
                markersize=8, color=colors[0], label='Makespan')
        plt.xlabel("Scheduling Algorithm", fontsize=12)
        plt.ylabel("Makespan (seconds)", fontsize=12)
        plt.title("Makespan Comparison", fontsize=14, fontweight='bold')
        plt.xticks(x_pos, df_makespan["algorithm"], rotation=45, ha='right')
        plt.grid(axis='y', alpha=0.3)
        plt.legend()
        plt.ylim(bottom=0)
        plt.tight_layout()
        plt.savefig(f"{plot_dir}/makespan.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    # Energy plot (line graph)
    df_energy = df.dropna(subset=["energy"])
    if len(df_energy) > 0:
        plt.figure(figsize=(12, 6))
        x_pos = np.arange(len(df_energy["algorithm"]))
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        plt.plot(x_pos, df_energy["energy"], marker='s', linewidth=2, 
                markersize=8, color=colors[1], label='Energy Consumption')
        plt.xlabel("Scheduling Algorithm", fontsize=12)
        plt.ylabel("Energy Consumption", fontsize=12)
        plt.title("Energy Consumption Comparison", fontsize=14, fontweight='bold')
        plt.xticks(x_pos, df_energy["algorithm"], rotation=45, ha='right')
        plt.grid(axis='y', alpha=0.3)
        plt.legend()
        plt.ylim(bottom=0)
        plt.tight_layout()
        plt.savefig(f"{plot_dir}/energy.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    # Utilization plot (line graph)
    df_util = df.dropna(subset=["utilization"])
    if len(df_util) > 0:
        plt.figure(figsize=(12, 6))
        x_pos = np.arange(len(df_util["algorithm"]))
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        plt.plot(x_pos, df_util["utilization"], marker='^', linewidth=2, 
                markersize=8, color=colors[2], label='Resource Utilization')
        plt.xlabel("Scheduling Algorithm", fontsize=12)
        plt.ylabel("Resource Utilization", fontsize=12)
        plt.title("Resource Utilization Comparison", fontsize=14, fontweight='bold')
        plt.xticks(x_pos, df_util["algorithm"], rotation=45, ha='right')
        plt.grid(axis='y', alpha=0.3)
        plt.legend()
        plt.ylim(bottom=0)
        plt.tight_layout()
        plt.savefig(f"{plot_dir}/utilization.png", dpi=300, bbox_inches='tight')
        plt.close()

st.title("🚀 DRL-Based Cloud Task Scheduling System")

# ---------------- CSV UPLOAD ----------------
st.header("📂 Upload Workload CSV")

uploaded_file = st.file_uploader(
    "Upload workload CSV file",
    type=["csv"]
)

if uploaded_file:
    # Show loading indicator with progress
    status_container = st.empty()
    status_container.info("📥 Reading CSV file...")
    df, error = load_and_preprocess_csv(uploaded_file)
    status_container.empty()
    
    if error:
        st.error(error)
        st.stop()
    
    if df is None:
        st.error("Failed to load CSV file")
        st.stop()
    
    st.success(f"CSV uploaded successfully! ({len(df):,} tasks loaded)")
    
    # Show dataset info (compute once and cache)
    num_tasks = len(df)
    submit_min = float(df['submit_time'].min())
    submit_max = float(df['submit_time'].max())
    avg_runtime = float(df['run_time'].mean())
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Tasks", f"{num_tasks:,}")
    with col2:
        st.metric("Time Range", f"{submit_min:.1f} - {submit_max:.1f}")
    with col3:
        st.metric("Avg Runtime", f"{avg_runtime:.2f}")
    
    # Show preview (limited rows for performance)
    with st.expander("📋 Dataset Preview (first 10 rows)", expanded=False):
        st.dataframe(df.head(10), use_container_width=True)

    # Dataset size optimization
    MAX_RECOMMENDED_TASKS = 10000
    if len(df) > MAX_RECOMMENDED_TASKS:
        st.warning(f"⚠️ Large dataset detected ({len(df):,} tasks). Processing may take longer.")
        use_sample = st.checkbox(
            f"Use random sample of {MAX_RECOMMENDED_TASKS:,} tasks for faster processing",
            value=False,
            help="This will randomly sample tasks from your dataset to speed up processing"
        )
        if use_sample:
            df = df.sample(n=min(MAX_RECOMMENDED_TASKS, len(df)), random_state=42).reset_index(drop=True)
            st.info(f"Using sampled dataset with {len(df):,} tasks")

    # Save uploaded file (only if not cached or changed)
    os.makedirs("data/uploads", exist_ok=True)
    csv_path = "data/uploads/user_workload.csv"
    
    # Use faster CSV writing with optimized settings
    # Only save if file doesn't exist or data changed
    # Use compression or parquet for very large files (future optimization)
    try:
        df.to_csv(csv_path, index=False, mode='w', float_format='%.6f')
    except Exception as e:
        st.warning(f"Could not save CSV file: {e}. Continuing with in-memory data.")

    # ---------------- USER OPTIONS ----------------
    st.header("⚙️ Configuration")

    mode = st.radio(
        "Select Scheduling Mode",
        ("Existing Schedulers Only", "Existing + DRL Scheduler")
    )

    num_vms = st.number_input(
        "Number of Virtual Machines",
        min_value=1,
        max_value=20,
        value=5
    )

    episodes = 0
    if mode == "Existing + DRL Scheduler":
        episodes = st.number_input(
            "Training Episodes (DRL)",
            min_value=50,
            max_value=1000,
            value=300,
            step=50
        )

    # ---------------- RUN BUTTON ---------------- 
    if st.button("▶️ Run Scheduling"):
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Step 1: Training (if needed)
            if mode == "Existing + DRL Scheduler":
                status_text.text(f"Training DRL model with {episodes} episodes and {num_vms} VMs...")
                progress_bar.progress(10)
                train(
                    input_mode="1",
                    num_vms=num_vms,
                    episodes=episodes,
                    task_file=csv_path
                )
                progress_bar.progress(50)
            else:
                progress_bar.progress(20)

            # Step 2: Evaluation
            status_text.text("Evaluating scheduling algorithms...")
            include_drl = (mode == "Existing + DRL Scheduler")
            results_df = evaluate_algorithms(csv_path, include_drl=include_drl, num_vms=num_vms)
            progress_bar.progress(80)

            # Step 3: Generate plots
            status_text.text("Generating comparison graphs...")
            plot_dir = "results/plots"
            os.makedirs(plot_dir, exist_ok=True)
            
            try:
                generate_plots(results_df, plot_dir)
            except Exception as e:
                st.warning(f"Plot generation had issues: {e}")
                # Fallback to subprocess
                try:
                    subprocess.run([sys.executable, f"{plot_dir}/plot_makespan.py"], check=True, 
                                 cwd=os.path.dirname(os.path.abspath(__file__)), capture_output=True)
                    subprocess.run([sys.executable, f"{plot_dir}/plot_energy.py"], check=True, 
                                 cwd=os.path.dirname(os.path.abspath(__file__)), capture_output=True)
                    subprocess.run([sys.executable, f"{plot_dir}/plot_utilization.py"], check=True, 
                                 cwd=os.path.dirname(os.path.abspath(__file__)), capture_output=True)
                except Exception as e2:
                    st.error(f"Both plotting methods failed: {e2}")
            
            progress_bar.progress(100)
            status_text.text("✅ Processing completed!")
            
        except Exception as e:
            st.error(f"An error occurred: {str(e)}")
            st.exception(e)
        finally:
            # Clear progress indicators after a short delay
            import time
            time.sleep(0.5)
            progress_bar.empty()
            status_text.empty()

        st.success("Scheduling completed!")

        # ---------------- RESULTS ---------------- 
        st.header("📊 Comparison Table")
        st.dataframe(results_df)

        st.header("📈 Comparison Graphs")

        col1, col2, col3 = st.columns(3)

        with col1:
            if os.path.exists("results/plots/makespan.png"):
                st.image("results/plots/makespan.png", caption="Makespan Comparison")
            else:
                st.warning("Makespan plot not found")

        with col2:
            if os.path.exists("results/plots/energy.png"):
                st.image("results/plots/energy.png", caption="Energy Consumption")
            else:
                st.warning("Energy plot not found")

        with col3:
            if os.path.exists("results/plots/utilization.png"):
                st.image("results/plots/utilization.png", caption="Resource Utilization")
            else:
                st.warning("Utilization plot not found")

else:
    st.info("Please upload a CSV file to begin.")
