#!/usr/bin/env python3
"""
PK/PD Dataset Simulation Module

Simulates realistic pharmacokinetic data with:
- 1-compartment oral dosing model
- Population variability (log-normal random effects)
- Covariates (weight, age, sex) with allometric scaling
- Multiple dosing regimens
- Sparse sampling with noise and missingness
- LLOQ censoring
"""

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from typing import Dict, List, Tuple, Optional, Any
import yaml
import pickle
from pathlib import Path


class PKModel:
    """1-compartment oral dosing pharmacokinetic model."""

    def __init__(self, CL: float, V: float, Ka: float, F: float = 0.8):
        """
        Initialize PK model parameters.

        Args:
            CL: Clearance (L/h)
            V: Volume of distribution (L)
            Ka: Absorption rate constant (1/h)
            F: Bioavailability
        """
        self.CL = CL
        self.V = V
        self.Ka = Ka
        self.F = F
        self.ke = CL / V  # elimination rate constant

    def concentration_closed_form(self, t: np.ndarray, dose: float,
                                t_dose: float = 0.0) -> np.ndarray:
        """
        Compute concentration using closed-form solution for single dose.

        C(t) = (F * dose * Ka / (V * (Ka - ke))) * (exp(-ke * t) - exp(-Ka * t))

        Args:
            t: Time points (hours)
            dose: Dose amount (mg)
            t_dose: Dosing time (hours)

        Returns:
            Concentration array (mg/L)
        """
        t = np.asarray(t, dtype=np.float64)
        t_rel = t - t_dose
        t_rel = np.maximum(t_rel, 0)  # concentration = 0 before dosing

        if abs(self.Ka - self.ke) < 1e-10:  # handle Ka ≈ ke case
            return (self.F * dose * self.Ka / (self.V * self.ke)) * t_rel * np.exp(-self.ke * t_rel)
        else:
            factor = self.F * dose * self.Ka / (self.V * (self.Ka - self.ke))
            return factor * (np.exp(-self.ke * t_rel) - np.exp(-self.Ka * t_rel))

    def concentration_ode(self, t: np.ndarray, doses: List[float],
                         dose_times: List[float]) -> np.ndarray:
        """
        Compute concentration using ODE integration for multiple doses.

        Args:
            t: Time points (hours)
            doses: List of dose amounts (mg)
            dose_times: List of dosing times (hours)

        Returns:
            Concentration array (mg/L)
        """
        def pk_ode(t_val, y):
            """PK ODE system: d[A_gut]/dt, d[A_central]/dt"""
            A_gut, A_central = y

            # Add dose inputs at dosing times (using a small time window)
            dose_input = 0.0
            for dose, t_dose in zip(doses, dose_times):
                if abs(t_val - t_dose) < 1e-3:  # small time window around dosing
                    dose_input += self.F * dose

            dA_gut = -self.Ka * A_gut + dose_input
            dA_central = self.Ka * A_gut - self.ke * A_central

            return [dA_gut, dA_central]

        # Initial conditions - put first dose in gut at t=0
        y0 = [self.F * doses[0], 0.0]  # [A_gut, A_central]
        remaining_doses = doses[1:]
        remaining_times = dose_times[1:]

        # Solve ODE
        t_eval = np.sort(np.unique(np.concatenate([[0], t])))
        sol = solve_ivp(pk_ode, (0, t_eval.max()), y0,
                       t_eval=t_eval, method='LSODA', rtol=1e-8, atol=1e-10)

        if not sol.success:
            raise RuntimeError(f"ODE integration failed: {sol.message}")

        # Interpolate to requested time points
        A_central_interp = np.interp(t, sol.t, sol.y[1])
        return A_central_interp / self.V

    def concentration(self, t: np.ndarray, doses: List[float],
                     dose_times: List[float]) -> np.ndarray:
        """
        Compute concentration (chooses appropriate method based on regimen).

        Args:
            t: Time points (hours)
            doses: List of dose amounts (mg)
            dose_times: List of dosing times (hours)

        Returns:
            Concentration array (mg/L)
        """
        if len(doses) == 1:
            # Use closed-form for single dose
            return self.concentration_closed_form(t, doses[0], dose_times[0])
        else:
            # Use ODE integration for multiple doses
            return self.concentration_ode(t, doses, dose_times)


class PDModel:
    """Simple Emax pharmacodynamic model."""

    def __init__(self, E0: float = 100.0, Emax: float = 50.0, EC50: float = 10.0):
        """
        Initialize PD model parameters.

        Args:
            E0: Baseline effect
            Emax: Maximum effect
            EC50: Concentration for half-maximum effect (mg/L)
        """
        self.E0 = E0
        self.Emax = Emax
        self.EC50 = EC50

    def effect(self, concentration: np.ndarray) -> np.ndarray:
        """
        Compute effect from concentration.

        E = E0 + Emax * C / (EC50 + C)

        Args:
            concentration: Concentration values (mg/L)

        Returns:
            Effect values
        """
        return self.E0 + self.Emax * concentration / (self.EC50 + concentration)


class PopulationSimulator:
    """Simulates population PK/PD data with variability and covariates."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize population simulator.

        Args:
            config: Configuration dictionary
        """
        self.config = config

        # Population parameters
        self.CL_pop = config['population']['CL_pop']
        self.V_pop = config['population']['V_pop']
        self.Ka_pop = config['population']['Ka_pop']
        self.F = config['population']['F']

        # Variability
        self.omega_CL = config['variability']['omega_CL']
        self.omega_V = config['variability']['omega_V']
        self.omega_Ka = config['variability']['omega_Ka']

        # Covariates
        self.weight_params = config['covariates']['weight']
        self.age_params = config['covariates']['age']
        self.sex_ratio = config['covariates']['sex_ratio']

        # Covariate effects
        self.CL_weight_power = config['covariate_effects']['CL_weight_power']
        self.V_weight_power = config['covariate_effects']['V_weight_power']

        # Noise model
        self.sigma_p = config['noise']['sigma_p']
        self.sigma_a = config['noise']['sigma_a']
        self.LLOQ = config['noise']['LLOQ']

        # Dosing regimens
        self.regimens = config['dosing']['regimens']

        # Sampling
        self.sampling_schedules = config['sampling']
        self.time_jitter = config['sampling']['time_jitter']
        self.missing_rate = config['sampling']['missing_rate']

        # PD model (optional)
        self.pd_model = PDModel() if config.get('include_pd', False) else None

        # Random state
        self.rng = np.random.RandomState(config['dataset']['random_seed'])

    def generate_subject_parameters(self, n_subjects: int) -> pd.DataFrame:
        """
        Generate subject-specific parameters with variability and covariates.

        Args:
            n_subjects: Number of subjects

        Returns:
            DataFrame with subject parameters
        """
        subjects = []

        for i in range(n_subjects):
            # Generate covariates
            weight = self.rng.normal(self.weight_params['mean'],
                                   self.weight_params['std'])
            weight = np.clip(weight, self.weight_params['min'],
                           self.weight_params['max'])

            age = self.rng.normal(self.age_params['mean'],
                                self.age_params['std'])
            age = np.clip(age, self.age_params['min'],
                         self.age_params['max'])

            sex = self.rng.choice(['M', 'F'],
                                p=[1-self.sex_ratio, self.sex_ratio])

            # Generate random effects (log-normal)
            eta_CL = self.rng.normal(0, self.omega_CL)
            eta_V = self.rng.normal(0, self.omega_V)
            eta_Ka = self.rng.normal(0, self.omega_Ka)

            # Apply covariate effects (allometric scaling)
            weight_ref = 70.0  # reference weight
            CL_cov = (weight / weight_ref) ** self.CL_weight_power
            V_cov = (weight / weight_ref) ** self.V_weight_power

            # Individual parameters
            CL_i = self.CL_pop * CL_cov * np.exp(eta_CL)
            V_i = self.V_pop * V_cov * np.exp(eta_V)
            Ka_i = self.Ka_pop * np.exp(eta_Ka)

            subjects.append({
                'subject_id': f'SUBJ_{i+1:03d}',
                'CL': CL_i,
                'V': V_i,
                'Ka': Ka_i,
                'F': self.F,
                'weight': weight,
                'age': age,
                'sex': sex,
                'eta_CL': eta_CL,
                'eta_V': eta_V,
                'eta_Ka': eta_Ka
            })

        return pd.DataFrame(subjects)

    def generate_regimen_data(self, subjects_df: pd.DataFrame,
                            regimen_name: str) -> pd.DataFrame:
        """
        Generate PK data for a specific dosing regimen.

        Args:
            subjects_df: Subject parameters DataFrame
            regimen_name: Name of dosing regimen

        Returns:
            DataFrame with PK observations
        """
        regimen = self.regimens[regimen_name]
        doses = regimen['doses']
        dose_times = regimen['times']

        all_data = []

        for _, subject in subjects_df.iterrows():
            # Create PK model for this subject
            pk_model = PKModel(subject['CL'], subject['V'],
                             subject['Ka'], subject['F'])

            # Generate time grid (dense for ground truth)
            t_dense = np.linspace(0, max(dose_times) + 48, 1000)  # 48h follow-up

            # Compute true concentrations
            C_true = pk_model.concentration(t_dense, doses, dose_times)

            # Generate sparse samples
            sample_times = self._generate_sample_times(regimen_name)

            # Interpolate to sample times
            C_true_samples = np.interp(sample_times, t_dense, C_true)

            # Add measurement noise
            C_obs, censored_flags = self._add_measurement_noise(C_true_samples)

            # Create data records
            for t, C_true_val, C_obs_val, censored in zip(sample_times,
                                                        C_true_samples,
                                                        C_obs, censored_flags):
                # Random missingness
                if self.rng.random() < self.missing_rate:
                    continue

                record = {
                    'subject_id': subject['subject_id'],
                    'regimen': regimen_name,
                    'time': t,
                    'dose_amount': doses[0] if len(doses) == 1 else np.nan,  # for simplicity
                    'true_concentration': C_true_val,
                    'observed_concentration': C_obs_val,
                    'censored': censored,
                    'CL_true': subject['CL'],
                    'V_true': subject['V'],
                    'Ka_true': subject['Ka'],
                    'weight': subject['weight'],
                    'age': subject['age'],
                    'sex': subject['sex']
                }

                # Add PD data if enabled
                if self.pd_model is not None:
                    E_true = self.pd_model.effect(C_true_val)
                    E_obs, _ = self._add_measurement_noise([E_true], pd_noise=True)
                    record['true_effect'] = E_true
                    record['observed_effect'] = E_obs[0]

                all_data.append(record)

        return pd.DataFrame(all_data)

    def _generate_sample_times(self, regimen_name: str) -> np.ndarray:
        """Generate sparse sample times with jitter."""
        schedule = self.sampling_schedules['sparse']  # default to sparse

        # Add time jitter
        jittered_times = []
        for t in schedule:
            jitter = self.rng.uniform(-self.time_jitter, self.time_jitter)
            t_jittered = t * (1 + jitter)
            jittered_times.append(max(t_jittered, 0.1))  # minimum 0.1h

        return np.array(jittered_times)

    def _add_measurement_noise(self, concentrations: np.ndarray,
                             pd_noise: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """
        Add measurement noise and LLOQ censoring.

        Args:
            concentrations: True concentration values
            pd_noise: Whether this is PD (effect) data

        Returns:
            Tuple of (observed_values, censored_flags)
        """
        n = len(concentrations)

        # Proportional error
        eps_p = self.rng.normal(0, self.sigma_p, n)
        C_with_prop_error = concentrations * (1 + eps_p)

        # Additive error
        eps_a = self.rng.normal(0, self.sigma_a, n)
        C_noisy = C_with_prop_error + eps_a

        # Ensure non-negative
        C_noisy = np.maximum(C_noisy, 0)

        # LLOQ censoring
        censored = C_noisy < self.LLOQ
        C_noisy = np.where(censored, self.LLOQ, C_noisy)

        return C_noisy, censored

    def generate_dataset(self) -> pd.DataFrame:
        """
        Generate complete PK/PD dataset.

        Returns:
            DataFrame with all PK/PD observations
        """
        print("Generating subject parameters...")
        subjects_df = self.generate_subject_parameters(
            self.config['dataset']['n_subjects'])

        print("Generating PK data for regimens...")
        all_data = []

        for regimen_name in self.regimens.keys():
            print(f"  Processing regimen: {regimen_name}")
            regimen_data = self.generate_regimen_data(subjects_df, regimen_name)
            all_data.append(regimen_data)

        dataset = pd.concat(all_data, ignore_index=True)

        # Add split labels
        dataset = self._add_split_labels(dataset)

        return dataset

    def _add_split_labels(self, dataset: pd.DataFrame) -> pd.DataFrame:
        """Add train/val/test split labels by subject."""
        subject_ids = dataset['subject_id'].unique()
        n_subjects = len(subject_ids)

        # Shuffle subjects
        subject_ids = self.rng.permutation(subject_ids)

        # Split ratios
        train_split = self.config['dataset']['train_split']
        val_split = self.config['dataset']['val_split']

        n_train = int(n_subjects * train_split)
        n_val = int(n_subjects * val_split)

        train_subjects = set(subject_ids[:n_train])
        val_subjects = set(subject_ids[n_train:n_train+n_val])
        test_subjects = set(subject_ids[n_train+n_val:])

        # Add split column
        def get_split(subject_id):
            if subject_id in train_subjects:
                return 'train'
            elif subject_id in val_subjects:
                return 'val'
            else:
                return 'test'

        dataset['split'] = dataset['subject_id'].apply(get_split)
        return dataset


def main():
    """Main function for command-line usage."""
    import argparse

    parser = argparse.ArgumentParser(description="Generate PK/PD simulation dataset")
    parser.add_argument("--config", type=str, default="configs/data.yaml",
                       help="Path to config file")
    parser.add_argument("--output", type=str, help="Output path (overrides config)")

    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Override output path if specified
    if args.output:
        config['output']['save_path'] = args.output

    # Generate dataset
    simulator = PopulationSimulator(config)
    dataset = simulator.generate_dataset()

    # Save dataset
    output_path = Path(config['output']['save_path'])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Saving dataset to {output_path}")
    with open(output_path, 'wb') as f:
        pickle.dump(dataset, f)

    if config['output']['save_csv']:
        csv_path = output_path.with_suffix('.csv')
        print(f"Saving CSV to {csv_path}")
        dataset.to_csv(csv_path, index=False)

    print(f"Generated dataset with {len(dataset)} observations "
          f"from {dataset['subject_id'].nunique()} subjects")
    print("Split distribution:")
    print(dataset['split'].value_counts())


if __name__ == "__main__":
    main()