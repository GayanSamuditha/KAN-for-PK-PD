#!/usr/bin/env python3
"""
Figure generation script for PK/PD KAN benchmark.

Generates all figures and tables for the project report.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pickle
import yaml
from typing import Dict, List, Optional, Any

from .plots import (
    plot_pk_curves, plot_residuals_vs_time, plot_data_efficiency_curve,
    plot_ood_performance, plot_calibration_curve, plot_model_comparison,
    create_results_summary_plot, save_all_plots
)


def generate_all_figures(results_dir: str = "results",
                         figures_dir: str = "reports/figures",
                         reports_dir: str = "reports") -> Dict[str, str]:
    """
    Generate all figures for the project.

    Args:
        results_dir: Directory containing results
        figures_dir: Directory to save figures
        reports_dir: Directory to save reports

    Returns:
        Dictionary mapping figure names to file paths
    """
    Path(figures_dir).mkdir(parents=True, exist_ok=True)
    Path(reports_dir).mkdir(parents=True, exist_ok=True)

    generated_files = {}

    # Load results
    results_files = list(Path(results_dir).glob("*.pkl"))
    if not results_files:
        print("No results files found, generating example plots only")
        return generated_files

    try:
        # Load the latest results file
        results_file = max(results_files, key=lambda p: p.stat().st_mtime)
        with open(results_file, 'rb') as f:
            results = pickle.load(f)

        print(f"Loaded results from {results_file}")

    except Exception as e:
        print(f"Error loading results: {e}")
        return generated_files

    # Generate individual plots
    generated_files.update(_generate_individual_plots(results, figures_dir))

    # Generate summary plots
    generated_files.update(_generate_summary_plots(results, figures_dir))

    # Generate tables
    generated_files.update(_generate_tables(results, reports_dir))

    print(f"Generated {len(generated_files)} figures and tables")
    return generated_files


def _generate_individual_plots(results: Dict[str, Any], figures_dir: str) -> Dict[str, str]:
    """Generate individual plots."""
    files = {}

    # Example PK curves (if subject data available)
    if 'example_subject' in results:
        subject_data = results['example_subject']
        predictions = results.get('example_predictions', {})

        fig = plot_pk_curves(subject_data, predictions)
        filepath = f"{figures_dir}/pk_curves_example.png"
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)
        files['pk_curves'] = filepath

    # Residual plots
    if 'example_subject' in results and 'example_predictions' in results:
        subject_data = results['example_subject']
        predictions = results['example_predictions']

        fig = plot_residuals_vs_time(subject_data, predictions)
        filepath = f"{figures_dir}/residuals_example.png"
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)
        files['residuals'] = filepath

    return files


def _generate_summary_plots(results: Dict[str, Any], figures_dir: str) -> Dict[str, str]:
    """Generate summary plots."""
    files = {}

    # Data efficiency curve
    if 'data_efficiency' in results:
        fig = plot_data_efficiency_curve(results['data_efficiency'])
        filepath = f"{figures_dir}/data_efficiency.png"
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)
        files['data_efficiency'] = filepath

    # OOD performance
    if 'ood_performance' in results:
        fig = plot_ood_performance(results['ood_performance'])
        filepath = f"{figures_dir}/ood_performance.png"
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)
        files['ood_performance'] = filepath

    # Model comparison
    if 'model_comparison' in results:
        results_df = pd.DataFrame(results['model_comparison'])
        results_df['model'] = results_df.index
        fig = plot_model_comparison(results_df)
        filepath = f"{figures_dir}/model_comparison.png"
        fig.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)
        files['model_comparison'] = filepath

    # Comprehensive summary
    fig = create_results_summary_plot(results)
    filepath = f"{figures_dir}/results_summary.png"
    fig.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close(fig)
    files['results_summary'] = filepath

    return files


def _generate_tables(results: Dict[str, Any], reports_dir: str) -> Dict[str, str]:
    """Generate results tables."""
    files = {}

    # Model comparison table
    if 'model_comparison' in results:
        comparison_df = pd.DataFrame(results['model_comparison']).T

        # Format for display
        table_str = _format_results_table(comparison_df)

        # Save as text file
        filepath = f"{reports_dir}/model_comparison_table.txt"
        with open(filepath, 'w') as f:
            f.write("Model Performance Comparison\n")
            f.write("=" * 50 + "\n\n")
            f.write(table_str)

        files['model_comparison_table'] = filepath

        # Save as CSV
        csv_filepath = f"{reports_dir}/model_comparison_table.csv"
        comparison_df.to_csv(csv_filepath)
        files['model_comparison_csv'] = csv_filepath

    # Data efficiency table
    if 'data_efficiency' in results:
        efficiency_data = results['data_efficiency']

        # Convert to DataFrame
        efficiency_df = pd.DataFrame()

        for model_name, data in efficiency_data.items():
            if 'subject_counts' in data and 'rmse' in data:
                temp_df = pd.DataFrame({
                    'model': model_name,
                    'n_subjects': data['subject_counts'],
                    'rmse': data['rmse']
                })
                efficiency_df = pd.concat([efficiency_df, temp_df], ignore_index=True)

        if not efficiency_df.empty:
            # Pivot to wide format
            efficiency_table = efficiency_df.pivot(
                index='n_subjects', columns='model', values='rmse'
            )

            # Save as CSV
            filepath = f"{reports_dir}/data_efficiency_table.csv"
            efficiency_table.to_csv(filepath)
            files['data_efficiency_table'] = filepath

    return files


def _format_results_table(df: pd.DataFrame) -> str:
    """Format DataFrame as a nice text table."""
    # Select and format columns
    display_cols = []
    if 'rmse' in df.columns:
        display_cols.append('rmse')
    if 'mae' in df.columns:
        display_cols.append('mae')
    if 'r2' in df.columns:
        display_cols.append('r2')

    if not display_cols:
        display_cols = df.columns[:3]  # First 3 columns

    table_df = df[display_cols].copy()

    # Format numeric columns
    for col in table_df.columns:
        if table_df[col].dtype in ['float64', 'float32']:
            table_df[col] = table_df[col].apply(lambda x: '.4f')

    # Convert to string representation
    table_str = table_df.to_string(index=True, justify='left')
    return table_str


def create_example_results():
    """Create example results for testing visualization."""
    # Example model comparison
    model_comparison = {
        'mechanistic': {'rmse': 0.023, 'mae': 0.015, 'r2': 0.987},
        'mlp': {'rmse': 0.045, 'mae': 0.032, 'r2': 0.956},
        'neural_ode': {'rmse': 0.038, 'mae': 0.028, 'r2': 0.968},
        'kan_direct': {'rmse': 0.035, 'mae': 0.025, 'r2': 0.972},
        'kan_param': {'rmse': 0.031, 'mae': 0.022, 'r2': 0.978}
    }

    # Example data efficiency
    data_efficiency = {
        'mechanistic': {
            'subject_counts': [10, 20, 50, 100, 200, 500],
            'rmse': [0.15, 0.12, 0.08, 0.05, 0.035, 0.025]
        },
        'mlp': {
            'subject_counts': [10, 20, 50, 100, 200, 500],
            'rmse': [0.25, 0.18, 0.12, 0.08, 0.055, 0.042]
        },
        'kan_direct': {
            'subject_counts': [10, 20, 50, 100, 200, 500],
            'rmse': [0.22, 0.15, 0.09, 0.06, 0.045, 0.035]
        }
    }

    # Example OOD performance
    ood_performance = {
        'dose_shift': {'mechanistic': 0.045, 'mlp': 0.078, 'kan_direct': 0.062},
        'covariate_shift': {'mechanistic': 0.038, 'mlp': 0.085, 'kan_direct': 0.055},
        'regimen_shift': {'mechanistic': 0.052, 'mlp': 0.092, 'kan_direct': 0.068},
        'sampling_shift': {'mechanistic': 0.041, 'mlp': 0.075, 'kan_direct': 0.058}
    }

    results = {
        'model_comparison': model_comparison,
        'data_efficiency': data_efficiency,
        'ood_performance': ood_performance
    }

    return results


def main():
    """Main function for generating figures."""
    import argparse

    parser = argparse.ArgumentParser(description="Generate figures for PK/PD KAN benchmark")
    parser.add_argument("--results-dir", type=str, default="results",
                       help="Directory containing results")
    parser.add_argument("--figures-dir", type=str, default="reports/figures",
                       help="Directory to save figures")
    parser.add_argument("--reports-dir", type=str, default="reports",
                       help="Directory to save reports")
    parser.add_argument("--create-example", action="store_true",
                       help="Create example results for testing")

    args = parser.parse_args()

    if args.create_example:
        # Create example results for testing
        results = create_example_results()
        Path(args.results_dir).mkdir(exist_ok=True)
        with open(f"{args.results_dir}/example_results.pkl", 'wb') as f:
            pickle.dump(results, f)
        print(f"Created example results in {args.results_dir}/example_results.pkl")

    # Generate figures
    generated_files = generate_all_figures(
        args.results_dir, args.figures_dir, args.reports_dir
    )

    print("Generated files:")
    for name, path in generated_files.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()