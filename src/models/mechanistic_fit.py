#!/usr/bin/env python3
"""
Mechanistic PK/PD Fitting Baseline

Implements nonlinear least squares fitting of PK models to subject data.
Supports bootstrap uncertainty quantification.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.integrate import solve_ivp
from typing import Dict, List, Tuple, Optional, Any, Callable
import pickle
from pathlib import Path
import yaml


class MechanisticFitter:
    """
    Nonlinear least squares fitting of mechanistic PK models.

    Supports 1-compartment oral dosing with absorption, and handles
    multiple dosing regimens via superposition or ODE integration.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize mechanistic fitter.

        Args:
            config: Fitting configuration
        """
        self.config = config

        # Fitting method
        self.method = config['fitting']['method']
        self.use_closed_form = config['fitting']['use_closed_form']
        self.use_superposition = config['fitting']['use_superposition']

        # Optimization settings
        opt_config = config['optimization']
        self.algorithm = opt_config['algorithm']
        self.max_iter = opt_config['max_iter']
        self.ftol = opt_config['ftol']
        self.bounds = opt_config['bounds']

        # Per-subject fitting
        self.initial_guess = config['per_subject']['initial_guess']
        self.use_population_estimate = config['per_subject']['use_population_estimate']

        # Uncertainty
        uncertainty_config = config['uncertainty']
        self.n_bootstrap = uncertainty_config['n_bootstrap']
        self.bootstrap_method = uncertainty_config['bootstrap_method']

        # Convert bounds to scipy format
        self.parameter_bounds = [
            (self.bounds['CL'][0], self.bounds['CL'][1]),
            (self.bounds['V'][0], self.bounds['V'][1]),
            (self.bounds['Ka'][0], self.bounds['Ka'][1])
        ]

    def fit_subject(self, subject_data: pd.DataFrame,
                   regimen_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Fit PK model to individual subject data.

        Args:
            subject_data: Subject's PK observations
            regimen_info: Dosing regimen information

        Returns:
            Fitting results dictionary
        """
        # Extract data and ensure proper dtypes
        times = np.asarray(subject_data['time'].values, dtype=np.float64)
        concentrations = np.asarray(subject_data['observed_concentration'].values, dtype=np.float64)

        # Remove censored data points (set to LLOQ/2 for fitting)
        censored = np.asarray(subject_data['censored'].values, dtype=bool)
        valid_mask = ~censored
        times = times[valid_mask]
        concentrations = concentrations[valid_mask]

        if len(times) < 3:
            # Not enough data for reliable fitting
            return self._create_failed_fit_result()

        # Initial parameter guess
        if self.use_population_estimate:
            # Use population estimates as starting point
            theta0 = [self.initial_guess['CL'],
                     self.initial_guess['V'],
                     self.initial_guess['Ka']]
        else:
            theta0 = [10.0, 50.0, 1.5]  # Default values

        # Perform fitting
        try:
            result = minimize(
                self._objective_function,
                theta0,
                args=(times, concentrations, regimen_info),
                method=self.algorithm,
                bounds=self.parameter_bounds,
                options={'maxiter': self.max_iter, 'ftol': self.ftol}
            )

            # Check convergence
            if not result.success:
                print(f"Fitting failed: {result.message}")
                return self._create_failed_fit_result()

            # Check if parameters are reasonable
            CL_fit, V_fit, Ka_fit = result.x
            if not (np.isfinite(CL_fit) and np.isfinite(V_fit) and np.isfinite(Ka_fit) and
                    CL_fit > 0 and V_fit > 0 and Ka_fit > 0):
                print("Fitted parameters are not finite or positive")
                return self._create_failed_fit_result()

            # Extract fitted parameters
            CL_fit, V_fit, Ka_fit = result.x

            # Compute predictions and residuals
            C_pred = self._predict_concentrations(result.x, times, regimen_info)
            residuals = concentrations - C_pred
            rmse = np.sqrt(np.mean(residuals**2))

            fit_result = {
                'success': True,
                'CL': CL_fit,
                'V': V_fit,
                'Ka': Ka_fit,
                'convergence': result.success,
                'nfev': result.nfev,
                'n_samples': len(times),
                'rmse': rmse,
                'predictions': C_pred,
                'residuals': residuals,
                'times': times,
                'observed': concentrations
            }

        except Exception as e:
            print(f"Fitting error: {e}")
            fit_result = self._create_failed_fit_result()

        return fit_result

    def _objective_function(self, theta: np.ndarray, times: np.ndarray,
                           concentrations: np.ndarray,
                           regimen_info: Dict[str, Any]) -> float:
        """
        Objective function for nonlinear least squares.

        Args:
            theta: Parameter vector [CL, V, Ka]
            times: Observation times
            concentrations: Observed concentrations
            regimen_info: Dosing regimen info

        Returns:
            Sum of squared residuals
        """
        # Ensure theta is a numpy array
        theta = np.asarray(theta, dtype=np.float64)
        CL, V, Ka = theta

        # Ensure parameters are positive and finite
        if not (np.isfinite(CL) and np.isfinite(V) and np.isfinite(Ka) and
                CL > 0 and V > 0 and Ka > 0):
            return 1e10  # Large penalty

        # Predict concentrations
        try:
            C_pred = self._predict_concentrations(theta, times, regimen_info)
            # Ensure predictions are finite
            if not np.all(np.isfinite(C_pred)):
                return 1e10

            # Use log-transformed concentrations for better numerical stability
            C_pred_safe = np.maximum(C_pred, 1e-6)
            conc_safe = np.maximum(concentrations, 1e-6)
            residuals = np.log(C_pred_safe) - np.log(conc_safe)

            # Ensure residuals are finite
            if not np.all(np.isfinite(residuals)):
                return 1e10

            obj_val = float(np.sum(residuals**2))

            # Ensure objective value is finite
            if not np.isfinite(obj_val):
                return 1e10

            return obj_val
        except Exception as e:
            # Debug: print the error
            print(f"Objective function error: {e}")
            import traceback
            traceback.print_exc()
            return 1e10

    def _predict_concentrations(self, theta: np.ndarray, times: np.ndarray,
                               regimen_info: Dict[str, Any]) -> np.ndarray:
        """
        Predict concentrations using fitted parameters.

        Args:
            theta: Parameter vector [CL, V, Ka]
            times: Prediction times
            regimen_info: Dosing regimen info

        Returns:
            Predicted concentrations
        """
        # Ensure inputs are numpy arrays
        theta = np.asarray(theta, dtype=np.float64)
        times = np.asarray(times, dtype=np.float64)

        CL, V, Ka = theta
        F = 0.8  # Fixed bioavailability
        ke = CL / V

        # Get dosing information
        doses = np.asarray(regimen_info['doses'], dtype=np.float64)
        dose_times = np.asarray(regimen_info['times'], dtype=np.float64)

        if len(doses) == 1 and self.use_closed_form:
            # Use closed-form solution for single dose
            C_pred = self._concentration_closed_form(times, doses[0], dose_times[0],
                                                    CL, V, Ka, F)
        else:
            # Use superposition or ODE for multiple doses
            if self.use_superposition and len(doses) <= 5:
                C_pred = self._concentration_superposition(times, doses, dose_times,
                                                         CL, V, Ka, F)
            else:
                C_pred = self._concentration_ode(times, doses, dose_times, CL, V, Ka, F)

        return np.asarray(C_pred, dtype=np.float64)

    def _concentration_closed_form(self, t: np.ndarray, dose: float, t_dose: float,
                                  CL: float, V: float, Ka: float, F: float) -> np.ndarray:
        """Closed-form solution for single dose."""
        ke = CL / V
        t_rel = t - t_dose
        t_rel = np.maximum(t_rel, 0)

        if abs(Ka - ke) < 1e-10:
            # Handle Ka ≈ ke case
            return (F * dose * Ka / (V * ke)) * t_rel * np.exp(-ke * t_rel)
        else:
            factor = F * dose * Ka / (V * (Ka - ke))
            return factor * (np.exp(-ke * t_rel) - np.exp(-Ka * t_rel))

    def _concentration_superposition(self, t: np.ndarray, doses: List[float],
                                    dose_times: List[float], CL: float, V: float,
                                    Ka: float, F: float) -> np.ndarray:
        """Superposition principle for multiple doses."""
        C_total = np.zeros_like(t)

        for dose, t_dose in zip(doses, dose_times):
            C_single = self._concentration_closed_form(t, dose, t_dose, CL, V, Ka, F)
            C_total += C_single

        return C_total

    def _concentration_ode(self, t: np.ndarray, doses: List[float],
                          dose_times: List[float], CL: float, V: float,
                          Ka: float, F: float) -> np.ndarray:
        """ODE integration for complex dosing regimens."""
        def pk_ode(t_val, y):
            A_gut, A_central = y

            # Add dose inputs at dosing times
            dose_input = 0.0
            for dose, t_dose in zip(doses, dose_times):
                if abs(t_val - t_dose) < 1e-6:
                    dose_input += F * dose

            dA_gut = -Ka * A_gut + dose_input
            dA_central = Ka * A_gut - (CL/V) * A_central

            return [dA_gut, dA_central]

        # Initial conditions
        y0 = [0.0, 0.0]

        # Solve ODE
        t_eval = np.sort(np.unique(np.concatenate([[0], t])))
        sol = solve_ivp(pk_ode, (0, t_eval.max()), y0,
                       t_eval=t_eval, method='LSODA', rtol=1e-8, atol=1e-10)

        if not sol.success:
            raise RuntimeError(f"ODE integration failed: {sol.message}")

        # Interpolate to requested times
        A_central_interp = np.interp(t, sol.t, sol.y[1])
        return A_central_interp / V

    def _create_failed_fit_result(self) -> Dict[str, Any]:
        """Create result for failed fitting."""
        return {
            'success': False,
            'CL': np.nan,
            'V': np.nan,
            'Ka': np.nan,
            'convergence': False,
            'nfev': 0,
            'n_samples': 0,
            'rmse': np.nan,
            'predictions': np.array([]),
            'residuals': np.array([]),
            'times': np.array([]),
            'observed': np.array([])
        }

    def bootstrap_uncertainty(self, subject_data: pd.DataFrame,
                            regimen_info: Dict[str, Any],
                            fitted_params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Bootstrap uncertainty quantification for fitted parameters.

        Args:
            subject_data: Subject's PK observations
            regimen_info: Dosing regimen information
            fitted_params: Previously fitted parameters

        Returns:
            Bootstrap results
        """
        if not fitted_params['success']:
            return {'bootstrap_success': False}

        # Extract original data
        times = fitted_params['times']
        concentrations = fitted_params['observed']
        n_samples = len(times)

        if n_samples < 3:
            return {'bootstrap_success': False}

        # Bootstrap resampling
        bootstrap_params = []
        bootstrap_predictions = []

        for b in range(self.n_bootstrap):
            try:
                # Resample with replacement
                indices = np.random.choice(n_samples, n_samples, replace=True)
                times_boot = times[indices]
                conc_boot = concentrations[indices]

                # Refit on bootstrap sample
                result_boot = minimize(
                    self._bootstrap_objective,
                    [fitted_params['CL'], fitted_params['V'], fitted_params['Ka']],
                    args=(times_boot, conc_boot, regimen_info, fitted_params),
                    method=self.algorithm,
                    bounds=self.parameter_bounds,
                    options={'maxiter': self.max_iter // 2}  # Fewer iterations for bootstrap
                )

                if result_boot.success:
                    CL_b, V_b, Ka_b = result_boot.x
                    bootstrap_params.append([CL_b, V_b, Ka_b])

                    # Predictions on original time grid
                    C_pred_b = self._predict_concentrations(result_boot.x, times, regimen_info)
                    bootstrap_predictions.append(C_pred_b)

            except:
                continue

        if len(bootstrap_params) < self.n_bootstrap * 0.5:
            return {'bootstrap_success': False}

        bootstrap_params = np.array(bootstrap_params)
        bootstrap_predictions = np.array(bootstrap_predictions)

        # Parameter uncertainty
        param_stats = {
            'CL_mean': np.mean(bootstrap_params[:, 0]),
            'CL_std': np.std(bootstrap_params[:, 0]),
            'CL_95CI': [np.percentile(bootstrap_params[:, 0], 2.5),
                       np.percentile(bootstrap_params[:, 0], 97.5)],
            'V_mean': np.mean(bootstrap_params[:, 1]),
            'V_std': np.std(bootstrap_params[:, 1]),
            'V_95CI': [np.percentile(bootstrap_params[:, 1], 2.5),
                      np.percentile(bootstrap_params[:, 1], 97.5)],
            'Ka_mean': np.mean(bootstrap_params[:, 2]),
            'Ka_std': np.std(bootstrap_params[:, 2]),
            'Ka_95CI': [np.percentile(bootstrap_params[:, 2], 2.5),
                       np.percentile(bootstrap_params[:, 2], 97.5)]
        }

        # Prediction uncertainty
        pred_stats = {
            'pred_mean': np.mean(bootstrap_predictions, axis=0),
            'pred_std': np.std(bootstrap_predictions, axis=0),
            'pred_95CI_lower': np.percentile(bootstrap_predictions, 2.5, axis=0),
            'pred_95CI_upper': np.percentile(bootstrap_predictions, 97.5, axis=0)
        }

        return {
            'bootstrap_success': True,
            'n_successful_boot': len(bootstrap_params),
            'parameter_uncertainty': param_stats,
            'prediction_uncertainty': pred_stats,
            'bootstrap_params': bootstrap_params,
            'bootstrap_predictions': bootstrap_predictions
        }

    def _bootstrap_objective(self, theta: np.ndarray, times_boot: np.ndarray,
                            conc_boot: np.ndarray, regimen_info: Dict[str, Any],
                            original_fit: Dict[str, Any]) -> float:
        """Objective function for bootstrap fitting."""
        return self._objective_function(theta, times_boot, conc_boot, regimen_info)

    def fit_population(self, dataset_path: str, split: str = 'test') -> Dict[str, Any]:
        """
        Fit PK model to all subjects in a dataset split.

        Args:
            dataset_path: Path to dataset
            split: Data split to fit ('train', 'val', 'test')

        Returns:
            Population fitting results
        """
        # Load dataset
        with open(dataset_path, 'rb') as f:
            data = pickle.load(f)

        # Filter by split
        split_data = data[data['split'] == split].copy()
        subject_ids = split_data['subject_id'].unique()

        print(f"Fitting {len(subject_ids)} subjects in {split} split...")

        population_results = {}

        for i, subject_id in enumerate(subject_ids):
            if (i + 1) % 50 == 0:
                print(f"  Fitted {i+1}/{len(subject_ids)} subjects")

            subject_data = split_data[split_data['subject_id'] == subject_id]

            # Determine regimen
            regimen_name = subject_data['regimen'].iloc[0]
            if regimen_name == 'single_dose':
                regimen_info = {'doses': [100.0], 'times': [0.0]}
            elif regimen_name == 'multi_dose_q12h':
                regimen_info = {'doses': [100.0]*5, 'times': [0.0, 12.0, 24.0, 36.0, 48.0]}
            else:
                continue

            # Fit subject
            fit_result = self.fit_subject(subject_data, regimen_info)

            # Bootstrap uncertainty (optional, time-consuming)
            if fit_result['success'] and self.n_bootstrap > 0:
                bootstrap_result = self.bootstrap_uncertainty(subject_data, regimen_info, fit_result)
                fit_result['bootstrap'] = bootstrap_result

            population_results[subject_id] = fit_result

        return population_results


def main():
    """Main function for command-line fitting."""
    import argparse

    parser = argparse.ArgumentParser(description="Fit mechanistic PK models")
    parser.add_argument("--config", type=str, default="configs/fit_mechanistic.yaml",
                       help="Path to config file")
    parser.add_argument("--dataset", type=str, default="data/simulated_pkpd_dataset.pkl",
                       help="Path to dataset")
    parser.add_argument("--split", type=str, default="test",
                       help="Data split to fit")

    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Create fitter
    fitter = MechanisticFitter(config)

    # Fit population
    results = fitter.fit_population(args.dataset, args.split)

    # Save results
    output_path = Path(config['output']['fits_save_path'])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'wb') as f:
        pickle.dump(results, f)

    # Compute summary statistics
    successful_fits = [r for r in results.values() if r['success']]
    success_rate = len(successful_fits) / len(results)

    if successful_fits:
        rmses = [r['rmse'] for r in successful_fits]
        rmse_mean = np.mean(rmses)
        rmse_std = np.std(rmses)

        print(f"Successfully fitted {len(successful_fits)}/{len(results)} subjects ({success_rate:.1%})")
        print(".3f")
    else:
        print("No successful fits")

    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()