#!/usr/bin/env python3
"""
Measurement Noise Models for PK/PD Data

Implements realistic measurement error models used in pharmacometrics.
"""

import numpy as np
from typing import Tuple, Optional
from scipy import stats


class PKNoiseModel:
    """
    Pharmacokinetic measurement noise model.

    Implements combined proportional + additive error model:
    y = C * (1 + eps_p) + eps_a

    where eps_p ~ N(0, sigma_p^2), eps_a ~ N(0, sigma_a^2)
    """

    def __init__(self, sigma_p: float = 0.15, sigma_a: float = 0.5,
                 LLOQ: float = 1.0, random_seed: Optional[int] = None):
        """
        Initialize noise model.

        Args:
            sigma_p: Proportional error CV (coefficient of variation)
            sigma_a: Additive error SD (concentration units)
            LLOQ: Lower limit of quantification
            random_seed: Random seed for reproducibility
        """
        self.sigma_p = sigma_p
        self.sigma_a = sigma_a
        self.LLOQ = LLOQ
        self.rng = np.random.RandomState(random_seed)

    def add_noise(self, concentrations: np.ndarray,
                  censor: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Add measurement noise to concentration values.

        Args:
            concentrations: True concentration values
            censor: Whether to apply LLOQ censoring

        Returns:
            Tuple of (noisy_concentrations, censored_flags)
        """
        n = len(concentrations)

        # Proportional error: eps_p ~ N(0, sigma_p^2)
        eps_p = self.rng.normal(0, self.sigma_p, n)

        # Additive error: eps_a ~ N(0, sigma_a^2)
        eps_a = self.rng.normal(0, self.sigma_a, n)

        # Apply combined error model
        C_noisy = concentrations * (1 + eps_p) + eps_a

        # Ensure non-negative
        C_noisy = np.maximum(C_noisy, 0)

        # LLOQ censoring
        censored = np.zeros(n, dtype=bool)
        if censor:
            censored = C_noisy < self.LLOQ
            C_noisy = np.where(censored, self.LLOQ, C_noisy)

        return C_noisy, censored

    def get_noise_statistics(self, concentrations: np.ndarray,
                           n_samples: int = 1000) -> dict:
        """
        Compute noise statistics for given concentration range.

        Args:
            concentrations: Concentration values to evaluate
            n_samples: Number of noise samples per concentration

        Returns:
            Dictionary with noise statistics
        """
        stats_dict = {
            'concentration': concentrations,
            'cv_percent': [],
            'bias_percent': [],
            'censoring_rate': []
        }

        for C in concentrations:
            # Generate multiple noisy measurements
            C_repeated = np.full(n_samples, C)
            C_noisy, censored = self.add_noise(C_repeated, censor=True)

            # Coefficient of variation
            cv = np.std(C_noisy) / np.mean(C_noisy) * 100

            # Relative bias
            bias = (np.mean(C_noisy) - C) / C * 100

            # Censoring rate
            censor_rate = np.mean(censored) * 100

            stats_dict['cv_percent'].append(cv)
            stats_dict['bias_percent'].append(bias)
            stats_dict['censoring_rate'].append(censor_rate)

        return stats_dict


class PDNoiseModel:
    """
    Pharmacodynamic measurement noise model.

    Similar to PK but typically with different error characteristics.
    """

    def __init__(self, sigma_p: float = 0.10, sigma_a: float = 5.0,
                 random_seed: Optional[int] = None):
        """
        Initialize PD noise model.

        Args:
            sigma_p: Proportional error CV
            sigma_a: Additive error SD (effect units)
            random_seed: Random seed
        """
        self.sigma_p = sigma_p
        self.sigma_a = sigma_a
        self.rng = np.random.RandomState(random_seed)

    def add_noise(self, effects: np.ndarray) -> np.ndarray:
        """
        Add measurement noise to effect values.

        Args:
            effects: True effect values

        Returns:
            Noisy effect values
        """
        n = len(effects)

        # Proportional error
        eps_p = self.rng.normal(0, self.sigma_p, n)

        # Additive error
        eps_a = self.rng.normal(0, self.sigma_a, n)

        # Apply combined error
        E_noisy = effects * (1 + eps_p) + eps_a

        return E_noisy


def simulate_blq_scenario(n_subjects: int = 100, n_times: int = 10,
                         blq_rate: float = 0.3, random_seed: int = 42) -> dict:
    """
    Simulate below limit of quantification (BLQ) scenario.

    Useful for testing model robustness to censored data.

    Args:
        n_subjects: Number of subjects
        n_times: Number of time points per subject
        blq_rate: Target BLQ rate
        random_seed: Random seed

    Returns:
        Dictionary with simulated data and metadata
    """
    rng = np.random.RandomState(random_seed)

    # Generate true concentrations (exponential decay)
    times = np.linspace(0.5, 24, n_times)

    # Subject-specific parameters
    CL_pop, V_pop, Ka_pop = 10.0, 50.0, 1.5
    omega_CL, omega_V, omega_Ka = 0.3, 0.2, 0.5

    subjects_data = []

    for subj in range(n_subjects):
        # Individual parameters
        eta_CL = rng.normal(0, omega_CL)
        eta_V = rng.normal(0, omega_V)
        eta_Ka = rng.normal(0, omega_Ka)

        CL = CL_pop * np.exp(eta_CL)
        V = V_pop * np.exp(eta_V)
        Ka = Ka_pop * np.exp(eta_Ka)

        ke = CL / V

        # True concentrations (single dose of 100mg)
        dose = 100.0
        F = 0.8

        factor = F * dose * Ka / (V * (Ka - ke))
        C_true = factor * (np.exp(-ke * times) - np.exp(-Ka * times))

        # Adjust LLOQ to achieve target BLQ rate
        noise_model = PKNoiseModel(sigma_p=0.15, sigma_a=0.5, random_seed=random_seed+subj)
        LLOQ_candidates = np.logspace(-1, 2, 50)  # 0.1 to 100

        best_LLOQ = 1.0
        best_blq_rate = 0.0

        for LLOQ in LLOQ_candidates:
            noise_model.LLOQ = LLOQ
            _, censored = noise_model.add_noise(C_true, censor=True)
            actual_blq_rate = np.mean(censored)

            if abs(actual_blq_rate - blq_rate) < abs(best_blq_rate - blq_rate):
                best_blq_rate = actual_blq_rate
                best_LLOQ = LLOQ

        # Final simulation with best LLOQ
        noise_model.LLOQ = best_LLOQ
        C_obs, censored = noise_model.add_noise(C_true, censor=True)

        subject_data = {
            'subject_id': f'SUBJ_{subj+1:03d}',
            'times': times,
            'C_true': C_true,
            'C_obs': C_obs,
            'censored': censored,
            'CL': CL,
            'V': V,
            'Ka': Ka,
            'LLOQ': best_LLOQ
        }

        subjects_data.append(subject_data)

    return {
        'subjects': subjects_data,
        'target_blq_rate': blq_rate,
        'actual_blq_rate': np.mean([np.mean(s['censored']) for s in subjects_data]),
        'metadata': {
            'n_subjects': n_subjects,
            'n_times': n_times,
            'dose': 100.0,
            'times': times
        }
    }


def test_noise_models():
    """Test function for noise models."""
    import matplotlib.pyplot as plt

    # Test PK noise
    pk_noise = PKNoiseModel(sigma_p=0.15, sigma_a=0.5, LLOQ=1.0)

    # Concentration range
    concentrations = np.logspace(-1, 2, 20)  # 0.1 to 100

    # Get noise statistics
    stats = pk_noise.get_noise_statistics(concentrations, n_samples=1000)

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].plot(stats['concentration'], stats['cv_percent'])
    axes[0].set_xlabel('Concentration')
    axes[0].set_ylabel('CV (%)')
    axes[0].set_title('Coefficient of Variation')
    axes[0].set_xscale('log')

    axes[1].plot(stats['concentration'], stats['bias_percent'])
    axes[1].set_xlabel('Concentration')
    axes[1].set_ylabel('Relative Bias (%)')
    axes[1].set_title('Relative Bias')
    axes[1].set_xscale('log')

    axes[2].plot(stats['concentration'], stats['censoring_rate'])
    axes[2].set_xlabel('Concentration')
    axes[2].set_ylabel('Censoring Rate (%)')
    axes[2].set_title('BLQ Censoring Rate')
    axes[2].set_xscale('log')

    plt.tight_layout()
    plt.savefig('reports/figures/noise_characteristics.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("Noise model test plots saved to reports/figures/noise_characteristics.png")


if __name__ == "__main__":
    test_noise_models()