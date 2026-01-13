#!/usr/bin/env python3
"""
Sparse Sampling Strategies for PK/PD Data

Implements clinic-like sampling schedules with jitter and missingness.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Union
from scipy import interpolate


class SparseSampler:
    """
    Generates sparse sampling schedules typical of clinical PK studies.

    Supports multiple sampling paradigms:
    - Rich sampling (preclinical/dense)
    - Sparse sampling (clinical)
    - Adaptive sampling (D-optimal)
    """

    def __init__(self, time_jitter: float = 0.1, missing_rate: float = 0.2,
                 random_seed: Optional[int] = None):
        """
        Initialize sparse sampler.

        Args:
            time_jitter: Relative jitter for sampling times (±fraction)
            missing_rate: Fraction of planned samples to randomly drop
            random_seed: Random seed for reproducibility
        """
        self.time_jitter = time_jitter
        self.missing_rate = missing_rate
        self.rng = np.random.RandomState(random_seed)

    def get_schedule(self, schedule_type: str = 'sparse') -> np.ndarray:
        """
        Get predefined sampling schedule.

        Args:
            schedule_type: Type of schedule ('rich', 'sparse', 'pop_pk', 'adaptive')

        Returns:
            Array of sampling times (hours)
        """
        schedules = {
            'rich': np.array([0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 36.0, 48.0]),
            'sparse': np.array([1.0, 4.0, 12.0, 24.0]),
            'pop_pk': np.array([0.5, 2.0, 6.0, 12.0, 24.0]),  # Population PK style
            'minimal': np.array([1.0, 12.0, 24.0]),  # Very sparse
            'trough': np.array([0.0, 12.0, 24.0, 36.0, 48.0])  # Trough levels
        }

        if schedule_type not in schedules:
            raise ValueError(f"Unknown schedule type: {schedule_type}")

        return schedules[schedule_type]

    def apply_jitter(self, times: np.ndarray) -> np.ndarray:
        """
        Apply random time jitter to sampling schedule.

        Args:
            times: Original sampling times

        Returns:
            Jittered sampling times
        """
        # Relative jitter
        jitter_factors = self.rng.uniform(-self.time_jitter, self.time_jitter, len(times))
        jittered_times = times * (1 + jitter_factors)

        # Ensure non-negative and minimum spacing
        jittered_times = np.maximum(jittered_times, 0.1)  # Minimum 6 minutes

        # Sort in case jitter caused reordering
        jittered_times = np.sort(jittered_times)

        return jittered_times

    def apply_missingness(self, times: np.ndarray) -> np.ndarray:
        """
        Apply random missingness to sampling schedule.

        Args:
            times: Sampling times

        Returns:
            Times with some samples randomly removed
        """
        if self.missing_rate == 0:
            return times

        # Randomly keep samples
        keep_mask = self.rng.random(len(times)) > self.missing_rate

        # Always keep at least 2 samples (for minimal identifiability)
        if np.sum(keep_mask) < 2:
            keep_indices = self.rng.choice(len(times), size=2, replace=False)
            keep_mask = np.zeros(len(times), dtype=bool)
            keep_mask[keep_indices] = True

        return times[keep_mask]

    def sample_schedule(self, schedule_type: str = 'sparse',
                       apply_jitter: bool = True,
                       apply_missing: bool = True) -> np.ndarray:
        """
        Generate a complete sampling schedule with jitter and missingness.

        Args:
            schedule_type: Base schedule type
            apply_jitter: Whether to apply time jitter
            apply_missing: Whether to apply random missingness

        Returns:
            Final sampling times
        """
        # Get base schedule
        times = self.get_schedule(schedule_type)

        # Apply jitter
        if apply_jitter:
            times = self.apply_jitter(times)

        # Apply missingness
        if apply_missing:
            times = self.apply_missingness(times)

        return times


class AdaptiveSampler:
    """
    Adaptive sampling for optimal PK parameter estimation.

    Uses D-optimal design principles to select sampling times.
    """

    def __init__(self, n_samples: int = 4, time_range: Tuple[float, float] = (0.1, 48.0),
                 random_seed: Optional[int] = None):
        """
        Initialize adaptive sampler.

        Args:
            n_samples: Number of samples to select
            time_range: (min_time, max_time) in hours
            random_seed: Random seed
        """
        self.n_samples = n_samples
        self.t_min, self.t_max = time_range
        self.rng = np.random.RandomState(random_seed)

    def d_optimal_times(self, pk_model_params: Dict[str, float],
                       n_candidates: int = 100) -> np.ndarray:
        """
        Select D-optimal sampling times for PK parameter estimation.

        Args:
            pk_model_params: PK parameters for Fisher information calculation
            n_candidates: Number of candidate times to evaluate

        Returns:
            Optimal sampling times
        """
        # Candidate times (log-spaced for better coverage)
        t_candidates = np.logspace(np.log10(self.t_min), np.log10(self.t_max), n_candidates)

        # Simplified D-optimal selection (greedy approach)
        selected_times = []

        for _ in range(self.n_samples):
            best_time = None
            best_criterion = -np.inf

            for t in t_candidates:
                if t in selected_times:
                    continue

                # Calculate Fisher information contribution
                fisher_contrib = self._fisher_information(t, pk_model_params, selected_times)

                if fisher_contrib > best_criterion:
                    best_criterion = fisher_contrib
                    best_time = t

            if best_time is not None:
                selected_times.append(best_time)

        return np.array(sorted(selected_times))

    def _fisher_information(self, t: float, params: Dict[str, float],
                          existing_times: List[float]) -> float:
        """
        Calculate Fisher information contribution for a sampling time.

        Simplified implementation - in practice would use full PK model derivatives.

        Args:
            t: Candidate sampling time
            params: PK parameters
            existing_times: Already selected times

        Returns:
            Fisher information contribution
        """
        # Simplified sensitivity calculation for 1-compartment model
        CL, V, Ka = params['CL'], params['V'], params['Ka']
        ke = CL / V

        # Sensitivity of concentration to parameters at time t
        # dC/dCL, dC/dV, dC/dKa
        if abs(Ka - ke) < 1e-6:
            # Handle Ka ≈ ke case
            C = (Ka * t / ke) * np.exp(-ke * t) * (params.get('F', 0.8) * params.get('dose', 100) / V)
            dC_dCL = -C * t
            dC_dV = -C / V
            dC_dKa = C * (1/Ka - t)  # Approximation
        else:
            factor = params.get('F', 0.8) * params.get('dose', 100) * Ka / (V * (Ka - ke))
            exp_ke = np.exp(-ke * t)
            exp_Ka = np.exp(-Ka * t)

            C = factor * (exp_ke - exp_Ka)

            # Partial derivatives
            dC_dCL = -factor * t * (exp_ke - exp_Ka)  # Chain rule with ke = CL/V
            dC_dV = -factor * (exp_ke - exp_Ka) / V - factor * t * exp_ke * (CL/V**2)
            dC_dKa = factor * (t * exp_Ka - (exp_ke - exp_Ka)/(Ka - ke))

        # Fisher information matrix contribution (simplified)
        sensitivities = np.array([dC_dCL, dC_dV, dC_dKa])
        sigma2 = (0.15 * C)**2 + 0.5**2  # Combined error variance

        # D-optimal criterion (log det of Fisher information)
        fisher_contrib = np.sum(sensitivities**2) / sigma2

        return fisher_contrib


def interpolate_sparse_to_dense(sparse_times: np.ndarray, sparse_values: np.ndarray,
                               dense_times: np.ndarray,
                               interpolation_method: str = 'linear') -> np.ndarray:
    """
    Interpolate sparse measurements to dense time grid.

    Args:
        sparse_times: Sparse sampling times
        sparse_values: Sparse measurement values
        dense_times: Dense time grid for interpolation
        interpolation_method: Interpolation method ('linear', 'cubic', 'pchip')

    Returns:
        Interpolated values on dense grid
    """
    if len(sparse_times) < 2:
        # Cannot interpolate with < 2 points
        return np.full_like(dense_times, np.nan)

    if interpolation_method == 'linear':
        interp_func = interpolate.interp1d(sparse_times, sparse_values,
                                         kind='linear', bounds_error=False,
                                         fill_value=np.nan)
    elif interpolation_method == 'cubic':
        interp_func = interpolate.interp1d(sparse_times, sparse_values,
                                         kind='cubic', bounds_error=False,
                                         fill_value=np.nan)
    elif interpolation_method == 'pchip':
        interp_func = interpolate.PchipInterpolator(sparse_times, sparse_values,
                                                  extrapolate=False)
    else:
        raise ValueError(f"Unknown interpolation method: {interpolation_method}")

    return interp_func(dense_times)


def test_sampling_strategies():
    """Test and visualize different sampling strategies."""
    import matplotlib.pyplot as plt

    sampler = SparseSampler(time_jitter=0.1, missing_rate=0.2, random_seed=42)

    # Generate multiple realizations
    n_realizations = 20
    schedule_types = ['rich', 'sparse', 'pop_pk', 'minimal']

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for i, schedule_type in enumerate(schedule_types):
        ax = axes[i]

        # Get base schedule
        base_times = sampler.get_schedule(schedule_type)

        # Generate realizations
        all_times = []
        for _ in range(n_realizations):
            times = sampler.sample_schedule(schedule_type, apply_jitter=True, apply_missing=True)
            all_times.extend(times)

        # Plot
        ax.hist(all_times, bins=30, alpha=0.7, edgecolor='black')
        ax.axvline(np.mean(base_times), color='red', linestyle='--', linewidth=2,
                  label=f'Nominal times (n={len(base_times)})')

        ax.set_xlabel('Time (hours)')
        ax.set_ylabel('Frequency')
        ax.set_title(f'{schedule_type.capitalize()} Sampling')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('reports/figures/sampling_distributions.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("Sampling strategy test plots saved to reports/figures/sampling_distributions.png")


def compare_interpolation_methods():
    """Compare different interpolation methods for sparse PK data."""
    # Simulate sparse PK data
    t_dense = np.linspace(0.1, 24, 100)
    CL, V, Ka = 10.0, 50.0, 1.5
    ke = CL / V
    dose = 100.0
    F = 0.8

    # True concentrations
    factor = F * dose * Ka / (V * (Ka - ke))
    C_true = factor * (np.exp(-ke * t_dense) - np.exp(-Ka * t_dense))

    # Sparse sampling
    sampler = SparseSampler(random_seed=42)
    sparse_times = sampler.sample_schedule('sparse', apply_jitter=True, apply_missing=True)

    # Add noise to sparse samples
    from .noise import PKNoiseModel
    noise_model = PKNoiseModel(random_seed=42)
    C_sparse_true = factor * (np.exp(-ke * sparse_times) - np.exp(-Ka * sparse_times))
    C_sparse_noisy, _ = noise_model.add_noise(C_sparse_true)

    # Interpolate
    methods = ['linear', 'cubic', 'pchip']
    colors = ['blue', 'red', 'green']

    plt.figure(figsize=(10, 6))

    # Plot true curve
    plt.plot(t_dense, C_true, 'k-', linewidth=2, label='True concentration')

    # Plot sparse samples
    plt.scatter(sparse_times, C_sparse_noisy, color='black', s=50, zorder=5,
               label='Sparse samples (noisy)')

    # Plot interpolations
    for method, color in zip(methods, colors):
        C_interp = interpolate_sparse_to_dense(sparse_times, C_sparse_noisy,
                                             t_dense, method)
        plt.plot(t_dense, C_interp, color=color, linestyle='--', linewidth=2,
                label=f'{method.capitalize()} interpolation')

    plt.xlabel('Time (hours)')
    plt.ylabel('Concentration (mg/L)')
    plt.title('Interpolation Methods for Sparse PK Data')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')

    plt.tight_layout()
    plt.savefig('reports/figures/interpolation_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("Interpolation comparison plot saved to reports/figures/interpolation_comparison.png")


if __name__ == "__main__":
    test_sampling_strategies()
    compare_interpolation_methods()