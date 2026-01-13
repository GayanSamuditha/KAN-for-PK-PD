#!/usr/bin/env python3
"""
Streamlit Frontend for KAN for PK/PD Benchmark

A web interface for the PK/PD modeling benchmark application.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import pickle
import yaml
import sys
import os
from typing import Dict, Any, Optional
import time

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from data.simulate import PopulationSimulator
from models.mechanistic_fit import MechanisticFitter
from viz.plots import plot_pk_curves, plot_data_efficiency_curve, plot_model_comparison
from viz.figures import create_example_results

# Page configuration
st.set_page_config(
    page_title="KAN for PK/PD Benchmark",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #c3e6cb;
    }
</style>
""", unsafe_allow_html=True)


def main():
    """Main Streamlit application."""

    # Sidebar navigation
    st.sidebar.title("🧭 Navigation")
    page = st.sidebar.radio(
        "Choose a section:",
        ["🏠 Home", "📊 Data Generation", "🤖 Model Training", "📈 Results & Visualization", "🔍 Data Exploration"]
    )

    # Main content
    if page == "🏠 Home":
        show_home_page()
    elif page == "📊 Data Generation":
        show_data_generation_page()
    elif page == "🤖 Model Training":
        show_model_training_page()
    elif page == "📈 Results & Visualization":
        show_results_page()
    elif page == "🔍 Data Exploration":
        show_data_exploration_page()

    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📚 About")
    st.sidebar.info(
        "This is a benchmark for comparing Kolmogorov-Arnold Networks (KAN) "
        "against traditional approaches for PK/PD modeling."
    )
    st.sidebar.markdown("**Built with:** Streamlit, PyTorch, SciPy")


def show_home_page():
    """Display the home page."""
    st.markdown('<h1 class="main-header">💊 KAN for PK/PD Benchmark</h1>', unsafe_allow_html=True)

    st.markdown("""
    ## Welcome to the PK/PD Modeling Benchmark Platform

    This application provides an interactive interface for benchmarking different machine learning
    approaches against traditional mechanistic methods for pharmacokinetic/pharmacodynamic modeling.

    ### 🎯 Key Features

    - **📊 Interactive Data Generation**: Create realistic PK/PD datasets with customizable parameters
    - **🤖 Model Training**: Train and compare multiple modeling approaches
    - **📈 Rich Visualizations**: Explore results with interactive plots and charts
    - **🔍 Data Exploration**: Deep dive into generated datasets and model predictions

    ### 🔬 Available Models

    | Model | Type | Description |
    |-------|------|-------------|
    | **Mechanistic** | Traditional | Nonlinear least squares fitting of PK equations |
    | **MLP** | Neural Network | Multi-layer perceptron with engineered features |
    | **Neural ODE** | Structured | Differential equation-based compartment modeling |
    | **KAN-Direct** | Modern ML | Kolmogorov-Arnold Network predicting concentrations |
    | **KAN-Param** | Modern ML | KAN predicting PK parameters, then using equations |

    ### 🚀 Getting Started

    1. **Generate Data**: Start with the Data Generation tab to create your dataset
    2. **Train Models**: Use the Model Training tab to fit different approaches
    3. **Explore Results**: Check the Results & Visualization tab for comparisons
    4. **Analyze Data**: Use Data Exploration to understand your datasets better

    ---
    """)

    # Quick stats if results exist
    results_dir = Path("results")
    if results_dir.exists():
        pkl_files = list(results_dir.glob("*.pkl"))
        if pkl_files:
            st.markdown("### 📊 Current Results")
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Result Files", len(pkl_files))

            with col2:
                # Check if mechanistic results exist
                mech_file = results_dir / "mechanistic_fits.pkl"
                if mech_file.exists():
                    with open(mech_file, 'rb') as f:
                        mech_results = pickle.load(f)
                    n_success = sum(1 for r in mech_results.values() if r['success'])
                    st.metric("Mechanistic Fits", f"{n_success}/{len(mech_results)}")

            with col3:
                # Check dataset
                data_file = Path("data/simulated_pkpd_dataset.pkl")
                if data_file.exists():
                    with open(data_file, 'rb') as f:
                        data = pickle.load(f)
                    st.metric("Total Samples", len(data))

    # Example plots
    st.markdown("### 📈 Sample Visualizations")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Data Efficiency Curve**")
        st.markdown("*Performance vs number of training subjects*")
        # Create sample data efficiency plot
        fig = create_sample_efficiency_plot()
        st.pyplot(fig)

    with col2:
        st.markdown("**Model Comparison**")
        st.markdown("*Performance comparison across models*")
        fig = create_sample_comparison_plot()
        st.pyplot(fig)


def create_sample_efficiency_plot():
    """Create a sample data efficiency plot."""
    fig, ax = plt.subplots(figsize=(8, 5))

    # Sample data
    subjects = [10, 20, 50, 100, 200, 500]
    models = {
        'Mechanistic': [0.15, 0.12, 0.08, 0.05, 0.035, 0.025],
        'MLP': [0.25, 0.18, 0.12, 0.08, 0.055, 0.042],
        'KAN-Direct': [0.22, 0.15, 0.09, 0.06, 0.045, 0.035]
    }

    for model_name, rmse_values in models.items():
        ax.plot(subjects, rmse_values, 'o-', linewidth=2, markersize=6, label=model_name)

    ax.set_xlabel('Number of Training Subjects')
    ax.set_ylabel('Test RMSE')
    ax.set_title('Data Efficiency: Performance vs Training Data Size')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log')

    plt.tight_layout()
    return fig


def create_sample_comparison_plot():
    """Create a sample model comparison plot."""
    fig, ax = plt.subplots(figsize=(8, 5))

    models = ['Mechanistic', 'MLP', 'Neural ODE', 'KAN-Direct', 'KAN-Param']
    rmse_values = [0.023, 0.045, 0.038, 0.035, 0.031]

    bars = ax.bar(models, rmse_values, alpha=0.8, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
    ax.set_ylabel('RMSE')
    ax.set_title('Model Performance Comparison')
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar, value in zip(bars, rmse_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
               '.3f', ha='center', va='bottom', fontweight='bold')

    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    return fig


def show_data_generation_page():
    """Data generation page."""
    st.markdown('<h2 class="section-header">📊 Data Generation</h2>', unsafe_allow_html=True)

    st.markdown("""
    Generate realistic PK/PD datasets for benchmarking. Configure population parameters,
    variability, dosing regimens, and measurement characteristics.
    """)

    # Create tabs for different configuration sections
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["🏥 Population", "📈 Variability", "💊 Dosing", "📏 Sampling", "⚙️ Advanced"]
    )

    with tab1:
        st.markdown("### Population Parameters")
        col1, col2, col3 = st.columns(3)

        with col1:
            cl_pop = st.slider("Clearance (CL, L/h)", 5.0, 20.0, 10.0, 0.5)
            v_pop = st.slider("Volume (V, L)", 20.0, 100.0, 50.0, 5.0)

        with col2:
            ka_pop = st.slider("Absorption rate (Ka, 1/h)", 0.5, 3.0, 1.5, 0.1)
            f_bio = st.slider("Bioavailability (F)", 0.5, 1.0, 0.8, 0.05)

        with col3:
            n_subjects = st.slider("Number of subjects", 100, 2000, 500, 50)

    with tab2:
        st.markdown("### Inter-subject Variability")
        st.markdown("*Log-normal random effects on PK parameters*")

        col1, col2 = st.columns(2)

        with col1:
            omega_cl = st.slider("CL variability (CV)", 0.1, 0.8, 0.3, 0.05)
            omega_v = st.slider("V variability (CV)", 0.1, 0.6, 0.2, 0.05)

        with col2:
            omega_ka = st.slider("Ka variability (CV)", 0.2, 1.0, 0.5, 0.05)

        st.markdown("### Covariates")
        col1, col2, col3 = st.columns(3)

        with col1:
            weight_mean = st.slider("Weight mean (kg)", 50.0, 100.0, 70.0, 5.0)
            age_mean = st.slider("Age mean (years)", 20.0, 70.0, 45.0, 5.0)

        with col2:
            weight_std = st.slider("Weight std (kg)", 5.0, 25.0, 15.0, 1.0)
            age_std = st.slider("Age std (years)", 5.0, 20.0, 15.0, 1.0)

        with col3:
            sex_ratio = st.slider("Female proportion", 0.0, 1.0, 0.5, 0.05)

    with tab3:
        st.markdown("### Dosing Regimens")

        regimen_type = st.selectbox(
            "Regimen type",
            ["single_dose", "multi_dose_q12h", "multi_dose_q24h"]
        )

        if regimen_type == "single_dose":
            dose_amount = st.slider("Dose (mg)", 10.0, 500.0, 100.0, 10.0)
            st.info("Single oral dose regimen")
        else:
            dose_amount = st.slider("Dose per administration (mg)", 10.0, 300.0, 100.0, 10.0)
            if regimen_type == "multi_dose_q12h":
                st.info("Multiple doses every 12 hours for 5 days")
            else:
                st.info("Multiple doses every 24 hours for 7 days")

    with tab4:
        st.markdown("### Sparse Sampling")

        sampling_type = st.selectbox(
            "Sampling schedule",
            ["sparse", "rich", "pop_pk"]
        )

        if sampling_type == "sparse":
            st.info("Clinical-like sparse sampling: 4 time points per subject")
        elif sampling_type == "rich":
            st.info("Dense sampling for preclinical studies: 9 time points")
        else:
            st.info("Population PK sampling: 5 time points")

        time_jitter = st.slider("Time jitter (±%)", 0.0, 0.3, 0.1, 0.01)
        missing_rate = st.slider("Missing data rate", 0.0, 0.5, 0.2, 0.01)

    with tab5:
        st.markdown("### Measurement Characteristics")

        col1, col2 = st.columns(2)

        with col1:
            sigma_p = st.slider("Proportional error (CV)", 0.05, 0.3, 0.15, 0.01)
            sigma_a = st.slider("Additive error (mg/L)", 0.1, 2.0, 0.5, 0.1)

        with col2:
            lloq = st.slider("LLOQ (mg/L)", 0.01, 2.0, 0.1, 0.01)
            random_seed = st.number_input("Random seed", value=42, min_value=0)

        include_pd = st.checkbox("Include PD (pharmacodynamic) data", value=False)
        if include_pd:
            st.info("Will generate effect vs concentration data")

    # Generate button
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        if st.button("🚀 Generate Dataset", type="primary", use_container_width=True):
            with st.spinner("Generating PK/PD dataset... This may take a few moments."):

                # Build configuration
                config = build_dataset_config(
                    cl_pop, v_pop, ka_pop, f_bio, n_subjects,
                    omega_cl, omega_v, omega_ka,
                    weight_mean, weight_std, age_mean, age_std, sex_ratio,
                    regimen_type, dose_amount,
                    sampling_type, time_jitter, missing_rate,
                    sigma_p, sigma_a, lloq, random_seed, include_pd
                )

                try:
                    # Generate dataset
                    simulator = PopulationSimulator(config)
                    dataset = simulator.generate_dataset()

                    # Save dataset
                    data_dir = Path("data")
                    data_dir.mkdir(exist_ok=True)

                    dataset_path = data_dir / "simulated_pkpd_dataset.pkl"
                    with open(dataset_path, 'wb') as f:
                        pickle.dump(dataset, f)

                    # Save CSV
                    csv_path = data_dir / "simulated_pkpd_dataset.csv"
                    dataset.to_csv(csv_path, index=False)

                    # Display success message
                    st.markdown("""
                    <div class="success-message">
                        ✅ Dataset generated successfully!
                    </div>
                    """, unsafe_allow_html=True)

                    # Show summary statistics
                    col1, col2, col3, col4 = st.columns(4)

                    with col1:
                        st.metric("Total Samples", len(dataset))

                    with col2:
                        st.metric("Subjects", dataset['subject_id'].nunique())

                    with col3:
                        censored_rate = dataset['censored'].mean()
                        st.metric("BLQ Rate", ".1%")

                    with col4:
                        st.metric("Regimens", dataset['regimen'].nunique())

                    # Show data preview
                    st.markdown("### 📋 Data Preview")
                    st.dataframe(dataset.head(), use_container_width=True)

                    # Show basic statistics
                    st.markdown("### 📊 Summary Statistics")
                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown("**Concentration Statistics**")
                        conc_stats = dataset['observed_concentration'].describe()
                        st.dataframe(conc_stats)

                    with col2:
                        st.markdown("**Covariate Distributions**")
                        cov_stats = dataset[['weight', 'age']].describe()
                        st.dataframe(cov_stats)

                except Exception as e:
                    st.error(f"Error generating dataset: {str(e)}")
                    st.exception(e)


def build_dataset_config(cl_pop, v_pop, ka_pop, f_bio, n_subjects,
                        omega_cl, omega_v, omega_ka,
                        weight_mean, weight_std, age_mean, age_std, sex_ratio,
                        regimen_type, dose_amount,
                        sampling_type, time_jitter, missing_rate,
                        sigma_p, sigma_a, lloq, random_seed, include_pd):
    """Build configuration dictionary from UI inputs."""

    # Build dosing regimens
    regimens = {}
    if regimen_type == "single_dose":
        regimens["single_dose"] = {
            "doses": [dose_amount],
            "times": [0.0]
        }
    elif regimen_type == "multi_dose_q12h":
        regimens["multi_dose_q12h"] = {
            "doses": [dose_amount] * 9,  # 5 days q12h = 9 doses + 1
            "times": [i * 12.0 for i in range(9)]
        }
    else:  # multi_dose_q24h
        regimens["multi_dose_q24h"] = {
            "doses": [dose_amount] * 7,  # 7 days
            "times": [i * 24.0 for i in range(7)]
        }

    # Build sampling schedules
    sampling_schedules = {
        "sparse": [1.0, 4.0, 12.0, 24.0],
        "rich": [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 36.0, 48.0],
        "pop_pk": [0.5, 2.0, 6.0, 12.0, 24.0]
    }

    config = {
        "population": {
            "CL_pop": cl_pop,
            "V_pop": v_pop,
            "Ka_pop": ka_pop,
            "F": f_bio
        },
        "variability": {
            "omega_CL": omega_cl,
            "omega_V": omega_v,
            "omega_Ka": omega_ka
        },
        "covariates": {
            "weight": {
                "mean": weight_mean,
                "std": weight_std,
                "min": max(30.0, weight_mean - 3*weight_std),
                "max": weight_mean + 3*weight_std
            },
            "age": {
                "mean": age_mean,
                "std": age_std,
                "min": max(18.0, age_mean - 3*age_std),
                "max": age_mean + 3*age_std
            },
            "sex_ratio": sex_ratio
        },
        "covariate_effects": {
            "CL_weight_power": 0.75,
            "V_weight_power": 1.0
        },
        "noise": {
            "sigma_p": sigma_p,
            "sigma_a": sigma_a,
            "LLOQ": lloq
        },
        "dosing": {
            "regimens": regimens
        },
        "sampling": sampling_schedules[sampling_type],
        "sampling_extra": {
            "time_jitter": time_jitter,
            "missing_rate": missing_rate
        },
        "dataset": {
            "n_subjects": n_subjects,
            "train_split": 0.7,
            "val_split": 0.15,
            "test_split": 0.15,
            "random_seed": random_seed
        },
        "include_pd": include_pd,
        "output": {
            "save_path": "data/simulated_pkpd_dataset.pkl",
            "save_csv": True
        }
    }

    return config


def show_model_training_page():
    """Model training page."""
    st.markdown('<h2 class="section-header">🤖 Model Training</h2>', unsafe_allow_html=True)

    st.markdown("""
    Train different models on your generated PK/PD dataset. Compare mechanistic approaches
    with modern machine learning methods.
    """)

    # Check if dataset exists
    dataset_path = Path("data/simulated_pkpd_dataset.pkl")
    if not dataset_path.exists():
        st.warning("⚠️ No dataset found. Please generate a dataset first in the Data Generation tab.")
        return

    # Model selection
    st.markdown("### Select Models to Train")

    col1, col2 = st.columns(2)

    with col1:
        train_mechanistic = st.checkbox("Mechanistic Fitting", value=True)
        train_mlp = st.checkbox("MLP Baseline", value=False)

    with col2:
        train_neural_ode = st.checkbox("Neural ODE", value=False)
        train_kan = st.checkbox("KAN Models", value=False)

    # Training configuration
    st.markdown("### Training Configuration")

    col1, col2, col3 = st.columns(3)

    with col1:
        split_choice = st.selectbox(
            "Evaluation split",
            ["test", "val", "train"],
            help="Which data split to evaluate on"
        )

    with col2:
        n_bootstrap = st.slider(
            "Bootstrap samples (mechanistic)",
            10, 200, 50,
            help="Number of bootstrap resamples for uncertainty"
        )

    with col3:
        random_seed = st.number_input("Random seed", value=42, min_value=0)

    # Train button
    st.markdown("---")

    if st.button("🚀 Start Training", type="primary", use_container_width=True):
        progress_bar = st.progress(0)
        status_text = st.empty()

        # Load dataset
        status_text.text("Loading dataset...")
        with open(dataset_path, 'rb') as f:
            dataset = pickle.load(f)

        progress_bar.progress(10)

        results = {}

        # Train mechanistic model
        if train_mechanistic:
            status_text.text("Training mechanistic model...")

            config = {
                "fitting": {
                    "method": "least_squares",
                    "use_closed_form": True,
                    "use_superposition": True
                },
                "optimization": {
                    "algorithm": "SLSQP",
                    "max_iter": 1000,
                    "ftol": 1e-9,
                    "bounds": {
                        "CL": [0.1, 100.0],
                        "V": [1.0, 500.0],
                        "Ka": [0.01, 10.0]
                    }
                },
                "per_subject": {
                    "initial_guess": {"CL": 10.0, "V": 50.0, "Ka": 1.5},
                    "use_population_estimate": True
                },
                "uncertainty": {
                    "n_bootstrap": n_bootstrap,
                    "bootstrap_method": "subject_resample"
                }
            }

            fitter = MechanisticFitter(config)
            mech_results = fitter.fit_population(str(dataset_path), split_choice)

            # Compute summary statistics
            successful_fits = [r for r in mech_results.values() if r['success']]
            n_success = len(successful_fits)

            if successful_fits:
                rmses = [r['rmse'] for r in successful_fits]
                results['mechanistic'] = {
                    'success_rate': n_success / len(mech_results),
                    'mean_rmse': np.mean(rmses),
                    'std_rmse': np.std(rmses),
                    'detailed_results': mech_results
                }

            progress_bar.progress(40)

        # Placeholder for other models
        if train_mlp:
            status_text.text("MLP training not yet implemented in frontend...")
            time.sleep(1)
            results['mlp'] = {'status': 'not_implemented'}

        if train_neural_ode:
            status_text.text("Neural ODE training not yet implemented in frontend...")
            time.sleep(1)
            results['neural_ode'] = {'status': 'not_implemented'}

        if train_kan:
            status_text.text("KAN training not yet implemented in frontend...")
            time.sleep(1)
            results['kan'] = {'status': 'not_implemented'}

        progress_bar.progress(80)

        # Save results
        status_text.text("Saving results...")
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)

        if train_mechanistic and 'mechanistic' in results:
            results_path = results_dir / "mechanistic_fits_frontend.pkl"
            with open(results_path, 'wb') as f:
                pickle.dump(results['mechanistic']['detailed_results'], f)

        # Save summary
        summary_path = results_dir / "training_summary.pkl"
        with open(summary_path, 'wb') as f:
            pickle.dump(results, f)

        progress_bar.progress(100)
        status_text.text("Training completed!")

        # Display results
        st.markdown("""
        <div class="success-message">
            ✅ Training completed successfully!
        </div>
        """, unsafe_allow_html=True)

        # Show results summary
        if results:
            st.markdown("### 📊 Training Results")

            for model_name, model_results in results.items():
                if model_name == 'mechanistic' and 'success_rate' in model_results:
                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.metric(
                            f"{model_name.title()} Success Rate",
                            ".1%"
                        )

                    with col2:
                        st.metric(
                            f"{model_name.title()} Mean RMSE",
                            ".4f"
                        )

                    with col3:
                        st.metric(
                            f"{model_name.title()} RMSE Std",
                            ".4f"
                        )
                else:
                    st.info(f"{model_name.title()}: {model_results.get('status', 'completed')}")


def show_results_page():
    """Results and visualization page."""
    st.markdown('<h2 class="section-header">📈 Results & Visualization</h2>', unsafe_allow_html=True)

    st.markdown("""
    Explore and compare the results from different modeling approaches.
    View performance metrics, visualizations, and detailed analyses.
    """)

    # Load available results
    results_dir = Path("results")
    if not results_dir.exists():
        st.warning("⚠️ No results found. Please train some models first.")
        return

    # Check for different result types
    result_files = list(results_dir.glob("*.pkl"))
    result_options = [f.stem for f in result_files]

    if not result_options:
        st.warning("⚠️ No result files found in the results directory.")
        return

    # Select result file
    selected_result = st.selectbox("Select results to display:", result_options)

    if selected_result:
        result_path = results_dir / f"{selected_result}.pkl"

        try:
            with open(result_path, 'rb') as f:
                results = pickle.load(f)

            # Display based on result type
            if "mechanistic" in selected_result or "fit" in selected_result:
                display_mechanistic_results(results)
            elif "training_summary" in selected_result:
                display_training_summary(results)
            else:
                display_generic_results(results)

        except Exception as e:
            st.error(f"Error loading results: {str(e)}")

    # Generate sample visualizations
    st.markdown("### 📊 Sample Visualizations")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Data Efficiency**")
        if st.button("Generate Data Efficiency Plot"):
            fig = create_sample_efficiency_plot()
            st.pyplot(fig)

    with col2:
        st.markdown("**Model Comparison**")
        if st.button("Generate Model Comparison Plot"):
            fig = create_sample_comparison_plot()
            st.pyplot(fig)


def display_mechanistic_results(results):
    """Display mechanistic fitting results."""
    st.markdown("### Mechanistic Fitting Results")

    if isinstance(results, dict) and 'detailed_results' in results:
        results = results['detailed_results']

    # Compute summary statistics
    successful_fits = [r for r in results.values() if r['success']]
    n_success = len(successful_fits)
    n_total = len(results)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Subjects", n_total)

    with col2:
        st.metric("Successful Fits", n_success)

    with col3:
        success_rate = n_success / n_total if n_total > 0 else 0
        st.metric("Success Rate", ".1%")

    with col4:
        if successful_fits:
            rmses = [r['rmse'] for r in successful_fits]
            st.metric("Mean RMSE", ".4f")
        else:
            st.metric("Mean RMSE", "N/A")

    # Detailed results table
    if successful_fits:
        st.markdown("### 📋 Detailed Results")

        # Create summary DataFrame
        summary_data = []
        for subject_id, result in results.items():
            if result['success']:
                summary_data.append({
                    'Subject': subject_id,
                    'CL': ".2f",
                    'V': ".2f",
                    'Ka': ".2f",
                    'RMSE': ".4f",
                    'Samples': result['n_samples']
                })

        if summary_data:
            df = pd.DataFrame(summary_data)
            st.dataframe(df, use_container_width=True)

            # Download button
            csv = df.to_csv(index=False)
            st.download_button(
                label="📥 Download Results as CSV",
                data=csv,
                file_name="mechanistic_fits.csv",
                mime="text/csv",
                key="download_mechanistic_results"
            )


def display_training_summary(results):
    """Display training summary results."""
    st.markdown("### Training Summary")

    for model_name, model_results in results.items():
        st.markdown(f"#### {model_name.title()}")

        if isinstance(model_results, dict):
            if 'success_rate' in model_results:
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Success Rate", ".1%")

                with col2:
                    st.metric("Mean RMSE", ".4f")

                with col3:
                    st.metric("RMSE Std", ".4f")
            else:
                st.json(model_results)
        else:
            st.write(model_results)


def display_generic_results(results):
    """Display generic results."""
    st.markdown("### Results")

    if isinstance(results, dict):
        # Try to display as a nice table if possible
        if all(isinstance(v, (int, float, str)) for v in results.values()):
            df = pd.DataFrame(list(results.items()), columns=['Metric', 'Value'])
            st.dataframe(df, use_container_width=True)
        else:
            st.json(results)
    else:
        st.write(results)


def show_data_exploration_page():
    """Data exploration page."""
    st.markdown('<h2 class="section-header">🔍 Data Exploration</h2>', unsafe_allow_html=True)

    st.markdown("""
    Explore your generated PK/PD datasets. Visualize distributions, relationships,
    and characteristics of the data.
    """)

    # Check if dataset exists
    dataset_path = Path("data/simulated_pkpd_dataset.pkl")
    if not dataset_path.exists():
        st.warning("⚠️ No dataset found. Please generate a dataset first.")
        return

    # Load dataset
    try:
        with open(dataset_path, 'rb') as f:
            dataset = pickle.load(f)
    except Exception as e:
        st.error(f"Error loading dataset: {str(e)}")
        return

    # Dataset overview
    st.markdown("### 📊 Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Samples", len(dataset))

    with col2:
        st.metric("Subjects", dataset['subject_id'].nunique())

    with col3:
        st.metric("Regimens", dataset['regimen'].nunique())

    with col4:
        censored_rate = dataset['censored'].mean()
        st.metric("BLQ Rate", ".1%")

    # Data preview
    st.markdown("### 📋 Data Preview")
    st.dataframe(dataset.head(), use_container_width=True)

    # Split distribution
    st.markdown("### 📈 Data Split Distribution")
    split_counts = dataset['split'].value_counts()
    fig = px.pie(values=split_counts.values, names=split_counts.index,
                title="Data Split Distribution")
    st.plotly_chart(fig, use_container_width=True)

    # Concentration distribution
    st.markdown("### 📊 Concentration Distribution")

    col1, col2 = st.columns(2)

    with col1:
        # Overall distribution
        fig = px.histogram(dataset, x='observed_concentration', nbins=50,
                          title="Observed Concentration Distribution")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # By regimen
        fig = px.box(dataset, x='regimen', y='observed_concentration',
                    title="Concentration by Regimen")
        st.plotly_chart(fig, use_container_width=True)

    # Covariate analysis
    st.markdown("### 👥 Covariate Analysis")

    col1, col2, col3 = st.columns(3)

    with col1:
        fig = px.histogram(dataset, x='weight', nbins=30,
                          title="Weight Distribution")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.histogram(dataset, x='age', nbins=30,
                          title="Age Distribution")
        st.plotly_chart(fig, use_container_width=True)

    with col3:
        sex_counts = dataset['sex'].value_counts()
        fig = px.pie(values=sex_counts.values, names=sex_counts.index,
                    title="Sex Distribution")
        st.plotly_chart(fig, use_container_width=True)

    # Concentration vs time
    st.markdown("### ⏱️ Concentration vs Time")

    # Sample a few subjects for plotting
    sample_subjects = dataset['subject_id'].unique()[:5]

    fig = go.Figure()

    for subject_id in sample_subjects:
        subject_data = dataset[dataset['subject_id'] == subject_id]
        fig.add_trace(go.Scatter(
            x=subject_data['time'],
            y=subject_data['observed_concentration'],
            mode='lines+markers',
            name=f'Subject {subject_id}',
            hovertemplate='Time: %{x:.1f}h<br>Conc: %{y:.3f} mg/L'
        ))

    fig.update_layout(
        title="Concentration-Time Profiles (Sample Subjects)",
        xaxis_title="Time (hours)",
        yaxis_title="Concentration (mg/L)",
        yaxis_type="log"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Correlation analysis
    st.markdown("### 🔗 Correlation Analysis")

    # Select numeric columns for correlation
    numeric_cols = ['time', 'observed_concentration', 'true_concentration',
                   'weight', 'age']

    available_cols = [col for col in numeric_cols if col in dataset.columns]
    corr_data = dataset[available_cols].corr()

    fig = px.imshow(corr_data, text_auto=True,
                   title="Feature Correlation Matrix")
    st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()