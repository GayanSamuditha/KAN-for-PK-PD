#!/usr/bin/env python3
"""
Covariate Models for PK/PD Population Analysis

Implements covariate effects commonly used in pharmacometric modeling.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from scipy import stats


class CovariateModel:
    """
    Population covariate model with allometric scaling and other effects.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize covariate model.

        Args:
            config: Covariate configuration
        """
        self.config = config

        # Weight distribution
        weight_config = config['weight']
        self.weight_dist = stats.truncnorm(
            (weight_config['min'] - weight_config['mean']) / weight_config['std'],
            (weight_config['max'] - weight_config['mean']) / weight_config['std'],
            loc=weight_config['mean'],
            scale=weight_config['std']
        )

        # Age distribution
        age_config = config['age']
        self.age_dist = stats.truncnorm(
            (age_config['min'] - age_config['mean']) / age_config['std'],
            (age_config['max'] - age_config['mean']) / age_config['std'],
            loc=age_config['mean'],
            scale=age_config['std']
        )

        # Sex ratio
        self.sex_ratio = config['sex_ratio']

        # Covariate effects
        effects_config = config['covariate_effects']
        self.CL_weight_power = effects_config['CL_weight_power']
        self.V_weight_power = effects_config['V_weight_power']

        # Reference values
        self.weight_ref = 70.0  # kg, typical reference

    def generate_covariates(self, n_subjects: int,
                           random_seed: Optional[int] = None) -> pd.DataFrame:
        """
        Generate covariate values for population.

        Args:
            n_subjects: Number of subjects
            random_seed: Random seed

        Returns:
            DataFrame with covariate values
        """
        rng = np.random.RandomState(random_seed)

        covariates = []

        for i in range(n_subjects):
            # Generate covariates
            weight = self.weight_dist.rvs(random_state=rng)
            age = self.age_dist.rvs(random_state=rng)
            sex = 'F' if rng.random() < self.sex_ratio else 'M'

            covariates.append({
                'subject_id': f'SUBJ_{i+1:03d}',
                'weight': weight,
                'age': age,
                'sex': sex
            })

        return pd.DataFrame(covariates)

    def apply_covariate_effects(self, parameters: pd.DataFrame,
                               covariates: pd.DataFrame) -> pd.DataFrame:
        """
        Apply covariate effects to population parameters.

        Args:
            parameters: Base population parameters (CL, V, Ka)
            covariates: Covariate values

        Returns:
            Parameters with covariate effects applied
        """
        # Merge covariates
        params_with_cov = parameters.merge(covariates, on='subject_id')

        # Apply allometric scaling
        params_with_cov['CL_cov'] = (
            params_with_cov['CL'] *
            (params_with_cov['weight'] / self.weight_ref) ** self.CL_weight_power
        )

        params_with_cov['V_cov'] = (
            params_with_cov['V'] *
            (params_with_cov['weight'] / self.weight_ref) ** self.V_weight_power
        )

        # Ka typically not scaled with weight (absorption is more complex)
        params_with_cov['Ka_cov'] = params_with_cov['Ka']

        # Age effects (optional, simplified)
        # For example, slight decrease in CL with age
        age_effect_cl = 1.0 - 0.005 * (params_with_cov['age'] - 45)  # -0.5% per year from 45
        params_with_cov['CL_cov'] *= np.maximum(age_effect_cl, 0.5)  # Floor at 50%

        # Sex effects (optional, simplified)
        # Women typically have ~10-20% lower CL for some drugs
        sex_effect_cl = 0.9 if params_with_cov['sex'] == 'F' else 1.0
        params_with_cov['CL_cov'] *= sex_effect_cl

        return params_with_cov

    def get_covariate_statistics(self, covariates: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute covariate distribution statistics.

        Args:
            covariates: Covariate DataFrame

        Returns:
            Dictionary with statistics
        """
        stats_dict = {}

        # Weight statistics
        weight_data = covariates['weight']
        stats_dict['weight'] = {
            'mean': weight_data.mean(),
            'std': weight_data.std(),
            'median': weight_data.median(),
            'range': [weight_data.min(), weight_data.max()],
            'quartiles': weight_data.quantile([0.25, 0.75]).tolist()
        }

        # Age statistics
        age_data = covariates['age']
        stats_dict['age'] = {
            'mean': age_data.mean(),
            'std': age_data.std(),
            'median': age_data.median(),
            'range': [age_data.min(), age_data.max()],
            'quartiles': age_data.quantile([0.25, 0.75]).tolist()
        }

        # Sex distribution
        sex_counts = covariates['sex'].value_counts()
        stats_dict['sex'] = {
            'counts': sex_counts.to_dict(),
            'proportions': (sex_counts / len(covariates)).to_dict()
        }

        return stats_dict


class CovariateEffectAnalyzer:
    """
    Analyze and visualize covariate effects on PK parameters.
    """

    def __init__(self, covariate_model: CovariateModel):
        """
        Initialize analyzer.

        Args:
            covariate_model: Covariate model instance
        """
        self.cov_model = covariate_model

    def analyze_parameter_covariate_relationships(self,
                                                params_with_cov: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze relationships between covariates and parameters.

        Args:
            params_with_cov: Parameters with covariates applied

        Returns:
            Analysis results
        """
        analysis = {}

        # Weight vs CL relationship
        weight_cl_corr = params_with_cov['weight'].corr(params_with_cov['CL_cov'])
        analysis['weight_CL_correlation'] = weight_cl_corr

        # Weight vs V relationship
        weight_v_corr = params_with_cov['weight'].corr(params_with_cov['V_cov'])
        analysis['weight_V_correlation'] = weight_v_corr

        # Sex differences
        cl_by_sex = params_with_cov.groupby('sex')['CL_cov'].agg(['mean', 'std'])
        analysis['CL_by_sex'] = cl_by_sex.to_dict()

        v_by_sex = params_with_cov.groupby('sex')['V_cov'].agg(['mean', 'std'])
        analysis['V_by_sex'] = v_by_sex.to_dict()

        # Age effects
        age_cl_corr = params_with_cov['age'].corr(params_with_cov['CL_cov'])
        analysis['age_CL_correlation'] = age_cl_corr

        return analysis

    def simulate_covariate_shift_scenario(self, base_covariates: pd.DataFrame,
                                        shift_type: str) -> pd.DataFrame:
        """
        Simulate covariate shift scenarios for OOD testing.

        Args:
            base_covariates: Base covariate distribution
            shift_type: Type of shift ('weight_high', 'weight_low', 'age_old', etc.)

        Returns:
            Shifted covariate distribution
        """
        shifted_cov = base_covariates.copy()

        if shift_type == 'weight_high':
            # Shift to higher weight range
            mask = shifted_cov['weight'] > shifted_cov['weight'].median()
            shifted_cov = shifted_cov[mask].copy()
            # Or resample from higher weight distribution

        elif shift_type == 'weight_low':
            # Shift to lower weight range
            mask = shifted_cov['weight'] < shifted_cov['weight'].median()
            shifted_cov = shifted_cov[mask].copy()

        elif shift_type == 'age_old':
            # Shift to older population
            mask = shifted_cov['age'] > shifted_cov['age'].median()
            shifted_cov = shifted_cov[mask].copy()

        elif shift_type == 'age_young':
            # Shift to younger population
            mask = shifted_cov['age'] < shifted_cov['age'].median()
            shifted_cov = shifted_cov[mask].copy()

        elif shift_type == 'sex_female':
            # All female
            shifted_cov = shifted_cov[shifted_cov['sex'] == 'F'].copy()

        elif shift_type == 'sex_male':
            # All male
            shifted_cov = shifted_cov[shifted_cov['sex'] == 'M'].copy()

        return shifted_cov


def test_covariate_model():
    """Test covariate model generation and effects."""
    import matplotlib.pyplot as plt

    # Configuration
    config = {
        'weight': {'mean': 70.0, 'std': 15.0, 'min': 40.0, 'max': 120.0},
        'age': {'mean': 45.0, 'std': 15.0, 'min': 18.0, 'max': 80.0},
        'sex_ratio': 0.5,
        'covariate_effects': {'CL_weight_power': 0.75, 'V_weight_power': 1.0}
    }

    # Create model
    cov_model = CovariateModel(config)
    analyzer = CovariateEffectAnalyzer(cov_model)

    # Generate covariates
    covariates = cov_model.generate_covariates(1000, random_seed=42)

    # Generate base parameters with variability
    rng = np.random.RandomState(42)
    CL_pop, V_pop, Ka_pop = 10.0, 50.0, 1.5
    omega_CL, omega_V, omega_Ka = 0.3, 0.2, 0.5

    parameters = []
    for i in range(1000):
        eta_CL = rng.normal(0, omega_CL)
        eta_V = rng.normal(0, omega_V)
        eta_Ka = rng.normal(0, omega_Ka)

        parameters.append({
            'subject_id': f'SUBJ_{i+1:03d}',
            'CL': CL_pop * np.exp(eta_CL),
            'V': V_pop * np.exp(eta_V),
            'Ka': Ka_pop * np.exp(eta_Ka)
        })

    parameters_df = pd.DataFrame(parameters)

    # Apply covariate effects
    params_with_cov = cov_model.apply_covariate_effects(parameters_df, covariates)

    # Analyze relationships
    analysis = analyzer.analyze_parameter_covariate_relationships(params_with_cov)

    print("Covariate Analysis Results:")
    print(f"Weight-CL correlation: {analysis['weight_CL_correlation']:.3f}")
    print(f"Weight-V correlation: {analysis['weight_V_correlation']:.3f}")
    print(f"Age-CL correlation: {analysis['age_CL_correlation']:.3f}")
    print("\nCL by sex:")
    for sex, stats in analysis['CL_by_sex'].items():
        print(f"  {sex}: {stats['mean']:.2f} ± {stats['std']:.2f}")

    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Weight vs CL
    axes[0, 0].scatter(params_with_cov['weight'], params_with_cov['CL_cov'],
                      alpha=0.6, s=20)
    axes[0, 0].set_xlabel('Weight (kg)')
    axes[0, 0].set_ylabel('CL (L/h)')
    axes[0, 0].set_title('Weight vs Clearance')
    axes[0, 0].grid(True, alpha=0.3)

    # Weight vs V
    axes[0, 1].scatter(params_with_cov['weight'], params_with_cov['V_cov'],
                      alpha=0.6, s=20)
    axes[0, 1].set_xlabel('Weight (kg)')
    axes[0, 1].set_ylabel('V (L)')
    axes[0, 1].set_title('Weight vs Volume')
    axes[0, 1].grid(True, alpha=0.3)

    # Age vs CL
    axes[1, 0].scatter(params_with_cov['age'], params_with_cov['CL_cov'],
                      alpha=0.6, s=20)
    axes[1, 0].set_xlabel('Age (years)')
    axes[1, 0].set_ylabel('CL (L/h)')
    axes[1, 0].set_title('Age vs Clearance')
    axes[1, 0].grid(True, alpha=0.3)

    # Sex differences
    sex_data = [params_with_cov[params_with_cov['sex'] == sex]['CL_cov']
               for sex in ['M', 'F']]
    axes[1, 1].boxplot(sex_data, labels=['Male', 'Female'])
    axes[1, 1].set_ylabel('CL (L/h)')
    axes[1, 1].set_title('CL by Sex')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('reports/figures/covariate_effects.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("Covariate effects plot saved to reports/figures/covariate_effects.png")

    # Covariate statistics
    stats = cov_model.get_covariate_statistics(covariates)
    print("\nCovariate Distribution Statistics:")
    print(f"Weight: {stats['weight']['mean']:.1f} ± {stats['weight']['std']:.1f} kg")
    print(f"Age: {stats['age']['mean']:.1f} ± {stats['age']['std']:.1f} years")
    print(f"Sex ratio (F:M): {stats['sex']['proportions']['F']:.2f}:{stats['sex']['proportions']['M']:.2f}")


if __name__ == "__main__":
    test_covariate_model()