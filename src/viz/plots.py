#!/usr/bin/env python3
"""
Visualization functions for PK/PD modeling results.

Provides plotting functions for:
- PK concentration curves
- Residual plots
- Data efficiency curves
- OOD performance comparison
- Calibration plots
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Any, Tuple
import pickle
from pathlib import Path


def set_plot_style():
    """Set consistent plotting style."""
    plt.style.use('default')
    sns.set_palette("husl")

    # Set font sizes
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10

    # Set figure size
    plt.rcParams['figure.figsize'] = (10, 6)


def plot_pk_curves(subject_data: pd.DataFrame, predictions: Optional[Dict[str, np.ndarray]] = None,
                  save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot PK concentration curves for a subject.

    Args:
        subject_data: Subject's PK data
        predictions: Dictionary of model predictions
        save_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    set_plot_style()
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    # Plot observed data
    valid_mask = ~subject_data['censored']
    times_obs = subject_data.loc[valid_mask, 'time'].values
    conc_obs = subject_data.loc[valid_mask, 'observed_concentration'].values

    ax.scatter(times_obs, conc_obs, color='black', s=50, alpha=0.7,
              label='Observed (valid)', marker='o')

    # Plot censored data
    censored_mask = subject_data['censored']
    if censored_mask.any():
        times_cens = subject_data.loc[censored_mask, 'time'].values
        conc_cens = subject_data.loc[censored_mask, 'observed_concentration'].values
        ax.scatter(times_cens, conc_cens, color='red', s=50, alpha=0.7,
                  label='Observed (censored)', marker='x')

    # Plot true concentrations
    times_all = subject_data['time'].values
    conc_true = subject_data['true_concentration'].values
    ax.plot(times_all, conc_true, 'k-', linewidth=2, label='True concentration')

    # Plot model predictions
    if predictions:
        colors = ['blue', 'green', 'red', 'orange', 'purple']
        for i, (model_name, pred_conc) in enumerate(predictions.items()):
            color = colors[i % len(colors)]
            ax.plot(times_all, pred_conc, color=color, linewidth=2,
                   label=f'{model_name} prediction', linestyle='--')

    ax.set_xlabel('Time (hours)')
    ax.set_ylabel('Concentration (mg/L)')
    ax.set_title(f'PK Profile - Subject {subject_data["subject_id"].iloc[0]}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_residuals_vs_time(subject_data: pd.DataFrame,
                          predictions: Dict[str, np.ndarray],
                          save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot prediction residuals vs time.

    Args:
        subject_data: Subject's PK data
        predictions: Dictionary of model predictions
        save_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    set_plot_style()
    fig, axes = plt.subplots(1, len(predictions), figsize=(15, 5))

    if len(predictions) == 1:
        axes = [axes]

    times = subject_data['time'].values
    conc_true = subject_data['true_concentration'].values

    for i, (model_name, pred_conc) in enumerate(predictions.items()):
        ax = axes[i]

        residuals = conc_true - pred_conc

        ax.scatter(times, residuals, alpha=0.7, s=30)
        ax.axhline(y=0, color='red', linestyle='--', linewidth=1)

        ax.set_xlabel('Time (hours)')
        ax.set_ylabel('Residual (true - predicted)')
        ax.set_title(f'{model_name} Residuals')
        ax.grid(True, alpha=0.3)

        # Add some statistics
        rmse = np.sqrt(np.mean(residuals**2))
        mae = np.mean(np.abs(residuals))
        ax.text(0.05, 0.95, '.3f', transform=ax.transAxes, verticalalignment='top')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_data_efficiency_curve(results_dict: Dict[str, Dict[str, List[float]]],
                              save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot data efficiency curves showing performance vs number of subjects.

    Args:
        results_dict: Dictionary with model results for different subject counts
        save_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    set_plot_style()
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    colors = ['blue', 'green', 'red', 'orange', 'purple']
    markers = ['o', 's', '^', 'D', 'v']

    for i, (model_name, results) in enumerate(results_dict.items()):
        if 'subject_counts' in results and 'rmse_mean' in results:
            subject_counts = results['subject_counts']
            rmse_mean = results['rmse_mean']
            rmse_std = results.get('rmse_std', [0] * len(rmse_mean))

            color = colors[i % len(colors)]
            marker = markers[i % len(markers)]

            ax.errorbar(subject_counts, rmse_mean, yerr=rmse_std,
                       color=color, marker=marker, linewidth=2, markersize=8,
                       capsize=5, label=model_name)

    ax.set_xlabel('Number of Training Subjects')
    ax.set_ylabel('Test RMSE')
    ax.set_title('Data Efficiency: Performance vs Training Data Size')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_ood_performance(ood_results: Dict[str, Dict[str, float]],
                        save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot out-of-distribution performance comparison.

    Args:
        ood_results: Dictionary with OOD results
        save_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    set_plot_style()
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))

    # Extract data
    scenarios = list(ood_results.keys())
    models = list(ood_results[scenarios[0]].keys())

    x = np.arange(len(scenarios))
    width = 0.8 / len(models)

    for i, model in enumerate(models):
        rmse_values = [ood_results[scenario][model] for scenario in scenarios]

        ax.bar(x + i * width - width * (len(models) - 1) / 2,
              rmse_values, width, label=model, alpha=0.8)

    ax.set_xlabel('OOD Scenario')
    ax.set_ylabel('RMSE')
    ax.set_title('Out-of-Distribution Performance')
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_calibration_curve(predictions: np.ndarray, targets: np.ndarray,
                          uncertainties: Optional[np.ndarray] = None,
                          save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot calibration curve for uncertainty quantification.

    Args:
        predictions: Model predictions
        targets: True values
        uncertainties: Prediction uncertainties
        save_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    set_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Calibration curve
    ax1 = axes[0]

    if uncertainties is not None:
        # Sort by uncertainty
        sort_idx = np.argsort(uncertainties)
        uncertainties_sorted = uncertainties[sort_idx]
        errors = np.abs(predictions - targets)[sort_idx]

        # Bin by uncertainty percentile
        n_bins = 10
        bin_edges = np.percentile(uncertainties_sorted,
                                np.linspace(0, 100, n_bins + 1))

        bin_centers = []
        observed_errors = []

        for i in range(n_bins):
            mask = (uncertainties_sorted >= bin_edges[i]) & \
                   (uncertainties_sorted < bin_edges[i + 1])

            if mask.sum() > 0:
                bin_centers.append(np.mean(uncertainties_sorted[mask]))
                observed_errors.append(np.mean(errors[mask]))

        ax1.scatter(bin_centers, observed_errors, s=50, alpha=0.7)
        ax1.plot([0, max(bin_centers)], [0, max(bin_centers)],
                'r--', linewidth=2, label='Perfect calibration')

    ax1.set_xlabel('Predicted Uncertainty')
    ax1.set_ylabel('Observed Error')
    ax1.set_title('Calibration Curve')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Uncertainty distribution
    ax2 = axes[1]

    if uncertainties is not None:
        ax2.hist(uncertainties, bins=30, alpha=0.7, edgecolor='black')
        ax2.axvline(np.mean(uncertainties), color='red', linestyle='--',
                   linewidth=2, label='.3f')

    ax2.set_xlabel('Prediction Uncertainty')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Uncertainty Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_model_comparison(results_table: pd.DataFrame,
                         save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot model comparison table as a bar chart.

    Args:
        results_table: DataFrame with model comparison results
        save_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    set_plot_style()
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    # Get model names
    if 'model' in results_table.columns:
        models = results_table['model'].values
    else:
        models = results_table.index.values

    rmse_values = results_table.get('rmse', results_table.get('RMSE', [0] * len(models)))
    mae_values = results_table.get('mae', results_table.get('MAE', [np.nan] * len(models)))

    x = np.arange(len(models))
    width = 0.35

    ax.bar(x - width/2, rmse_values, width, label='RMSE', alpha=0.8)
    if not pd.isna(mae_values).all():
        ax.bar(x + width/2, mae_values, width, label='MAE', alpha=0.8)

    ax.set_xlabel('Model')
    ax.set_ylabel('Error')
    ax.set_title('Model Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def create_results_summary_plot(results_dict: Dict[str, Any],
                               save_path: Optional[str] = None) -> plt.Figure:
    """
    Create a comprehensive results summary plot.

    Args:
        results_dict: Dictionary containing all results
        save_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    set_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1. Data efficiency curve
    ax1 = axes[0, 0]
    if 'data_efficiency' in results_dict:
        efficiency_data = results_dict['data_efficiency']
        for model_name, data in efficiency_data.items():
            if 'subject_counts' in data and 'rmse' in data:
                ax1.plot(data['subject_counts'], data['rmse'],
                        marker='o', linewidth=2, label=model_name)

        ax1.set_xlabel('Training Subjects')
        ax1.set_ylabel('Test RMSE')
        ax1.set_title('Data Efficiency')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_xscale('log')

    # 2. OOD performance
    ax2 = axes[0, 1]
    if 'ood_performance' in results_dict:
        ood_data = results_dict['ood_performance']
        scenarios = list(ood_data.keys())
        models = list(ood_data[scenarios[0]].keys()) if scenarios else []

        if models:
            x = np.arange(len(scenarios))
            width = 0.8 / len(models)

            for i, model in enumerate(models):
                rmse_values = [ood_data[scenario].get(model, 0) for scenario in scenarios]
                ax2.bar(x + i * width - width * (len(models) - 1) / 2,
                       rmse_values, width, label=model, alpha=0.8)

            ax2.set_xlabel('OOD Scenario')
            ax2.set_ylabel('RMSE')
            ax2.set_title('OOD Generalization')
            ax2.set_xticks(x)
            ax2.set_xticklabels(scenarios, rotation=45, ha='right')
            ax2.legend()
            ax2.grid(True, alpha=0.3, axis='y')

    # 3. Model comparison
    ax3 = axes[1, 0]
    if 'model_comparison' in results_dict:
        comp_data = results_dict['model_comparison']
        models = list(comp_data.keys())
        rmse_values = [comp_data[model].get('rmse', 0) for model in models]

        ax3.bar(models, rmse_values, alpha=0.8)
        ax3.set_xlabel('Model')
        ax3.set_ylabel('RMSE')
        ax3.set_title('Model Comparison')
        ax3.grid(True, alpha=0.3, axis='y')

    # 4. Example predictions
    ax4 = axes[1, 1]
    if 'example_predictions' in results_dict:
        pred_data = results_dict['example_predictions']
        if 'time' in pred_data and 'true' in pred_data:
            ax4.plot(pred_data['time'], pred_data['true'],
                    'k-', linewidth=2, label='True')

            if 'predictions' in pred_data:
                for model_name, preds in pred_data['predictions'].items():
                    ax4.plot(pred_data['time'], preds,
                            linewidth=2, label=model_name)

            ax4.set_xlabel('Time (hours)')
            ax4.set_ylabel('Concentration (mg/L)')
            ax4.set_title('Example Predictions')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            ax4.set_yscale('log')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def save_all_plots(results_dir: str = "results", figures_dir: str = "reports/figures"):
    """
    Generate and save all plots from results.

    Args:
        results_dir: Directory containing results
        figures_dir: Directory to save figures
    """
    Path(figures_dir).mkdir(parents=True, exist_ok=True)

    # Load results if available
    results_files = list(Path(results_dir).glob("*.pkl"))
    if results_files:
        try:
            with open(results_files[0], 'rb') as f:
                results = pickle.load(f)

            # Create summary plot
            fig = create_results_summary_plot(results)
            fig.savefig(f"{figures_dir}/results_summary.png", dpi=150, bbox_inches='tight')
            plt.close(fig)

            print(f"Results summary plot saved to {figures_dir}/results_summary.png")

        except Exception as e:
            print(f"Error loading results: {e}")

    print(f"All plots saved to {figures_dir}/")


if __name__ == "__main__":
    # Test plotting functions
    set_plot_style()

    # Create a simple test plot
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    x = np.linspace(0, 10, 100)
    y = np.exp(-x/2) * 10

    ax.plot(x, y, 'b-', linewidth=2, label='Example PK curve')
    ax.scatter([1, 3, 6, 10], [8.5, 5.2, 2.1, 0.8],
              color='red', s=50, label='Observations')

    ax.set_xlabel('Time (hours)')
    ax.set_ylabel('Concentration (mg/L)')
    ax.set_title('Example PK/PD Plot')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    plt.tight_layout()
    plt.savefig('reports/figures/test_plot.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("Test plot saved to reports/figures/test_plot.png")