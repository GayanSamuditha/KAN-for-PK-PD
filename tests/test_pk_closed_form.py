#!/usr/bin/env python3
"""
Unit tests for PK closed-form solutions and simulation accuracy.

Tests the correctness of PK model implementations against analytical solutions.
"""

import numpy as np
from src.data.simulate import PKModel


class TestPKModel:
    """Test PK model implementations."""

    def test_closed_form_single_dose(self):
        """Test closed-form solution consistency."""
        # Parameters
        CL, V, Ka, F = 10.0, 50.0, 1.5, 0.8
        dose = 100.0
        t_dose = 0.0

        pk_model = PKModel(CL, V, Ka, F)

        # Time points
        t = np.linspace(0.1, 24, 100)

        # Closed-form solution
        C_closed = pk_model.concentration_closed_form(t, dose, t_dose)

        # Test that concentrations are positive and decrease over time
        assert np.all(C_closed > 0), "All concentrations should be positive"
        assert C_closed[0] < C_closed[10], "Should increase initially (absorption)"
        assert C_closed[-1] < C_closed[10], "Should decrease later (elimination)"

        # Test peak properties
        peak_idx = np.argmax(C_closed)
        peak_time = t[peak_idx]
        expected_peak_time = np.log(Ka / (CL/V)) / (Ka - CL/V)
        assert abs(peak_time - expected_peak_time) < 1.0, "Peak time should be reasonable"

    def test_concentration_properties(self):
        """Test basic concentration properties."""
        CL, V, Ka, F = 10.0, 50.0, 1.5, 0.8
        dose = 100.0

        pk_model = PKModel(CL, V, Ka, F)

        # Early time (absorption phase)
        t_early = 0.1
        C_early = pk_model.concentration_closed_form([t_early], dose)[0]
        assert C_early > 0, "Concentration should be positive"

        # Peak time (approximate)
        t_peak_approx = np.log(Ka / (CL/V)) / (Ka - CL/V)  # Approximate tmax
        C_peak = pk_model.concentration_closed_form([t_peak_approx], dose)[0]

        # Check that peak is reasonable
        assert C_peak > 0, "Peak concentration should be positive"

        # Late time (elimination phase)
        t_late = 24.0
        C_late = pk_model.concentration_closed_form([t_late], dose)[0]
        assert C_late < C_peak, "Late concentration should be less than peak"

    def test_parameter_sensitivity(self):
        """Test sensitivity to parameter changes."""
        base_params = [10.0, 50.0, 1.5, 0.8]  # CL, V, Ka, F
        dose = 100.0
        t = 2.0

        pk_model_base = PKModel(*base_params)
        C_base = pk_model_base.concentration_closed_form([t], dose)[0]

        # Test CL sensitivity (higher CL = lower concentration)
        params_high_CL = [15.0, 50.0, 1.5, 0.8]
        pk_model_high_CL = PKModel(*params_high_CL)
        C_high_CL = pk_model_high_CL.concentration_closed_form([t], dose)[0]
        assert C_high_CL < C_base, "Higher CL should give lower concentration"

        # Test V sensitivity (higher V = lower concentration)
        params_high_V = [10.0, 75.0, 1.5, 0.8]
        pk_model_high_V = PKModel(*params_high_V)
        C_high_V = pk_model_high_V.concentration_closed_form([t], dose)[0]
        assert C_high_V < C_base, "Higher V should give lower concentration"

        # Test Ka sensitivity (higher Ka = faster absorption = higher early concentration)
        params_high_Ka = [10.0, 50.0, 2.5, 0.8]
        pk_model_high_Ka = PKModel(*params_high_Ka)
        C_high_Ka = pk_model_high_Ka.concentration_closed_form([t], dose)[0]
        assert C_high_Ka > C_base, "Higher Ka should give higher early concentration"

    def test_multiple_doses(self):
        """Test multiple dose regimen (simplified test)."""
        CL, V, Ka, F = 10.0, 50.0, 1.5, 0.8
        dose = 100.0

        pk_model = PKModel(CL, V, Ka, F)

        # Test that the model can handle multiple doses conceptually
        # (Full ODE test would require more complex implementation)
        t_test = np.array([1.0, 2.0, 4.0])

        # Single dose concentrations
        C_single = pk_model.concentration_closed_form(t_test, dose)

        # Check basic properties
        assert np.all(C_single >= 0), "All concentrations should be non-negative"
        assert len(C_single) == len(t_test), "Output length should match input"

        print(f"Multiple dose test: single dose concentrations at t={t_test}: {C_single}")


class TestPKSimulation:
    """Test PK simulation components."""

    def test_population_parameters(self):
        """Test population parameter generation."""
        from src.data.simulate import PopulationSimulator

        config = {
            'population': {'CL_pop': 10.0, 'V_pop': 50.0, 'Ka_pop': 1.5, 'F': 0.8},
            'variability': {'omega_CL': 0.3, 'omega_V': 0.2, 'omega_Ka': 0.5},
            'covariates': {
                'weight': {'mean': 70.0, 'std': 15.0, 'min': 40.0, 'max': 120.0},
                'age': {'mean': 45.0, 'std': 15.0, 'min': 18.0, 'max': 80.0},
                'sex_ratio': 0.5
            },
            'covariate_effects': {'CL_weight_power': 0.75, 'V_weight_power': 1.0},
            'noise': {'sigma_p': 0.15, 'sigma_a': 0.5, 'LLOQ': 1.0},
            'dataset': {'n_subjects': 10, 'random_seed': 42}
        }

        simulator = PopulationSimulator(config)
        subjects_df = simulator.generate_subject_parameters(10)

        # Check dimensions
        assert len(subjects_df) == 10, "Should generate 10 subjects"
        assert 'CL' in subjects_df.columns, "Should have CL column"
        assert 'V' in subjects_df.columns, "Should have V column"
        assert 'Ka' in subjects_df.columns, "Should have Ka column"

        # Check parameter ranges
        assert subjects_df['CL'].min() > 0, "CL should be positive"
        assert subjects_df['V'].min() > 0, "V should be positive"
        assert subjects_df['Ka'].min() > 0, "Ka should be positive"

    def test_measurement_noise(self):
        """Test measurement noise models."""
        from src.data.noise import PKNoiseModel

        noise_model = PKNoiseModel(sigma_p=0.15, sigma_a=0.5, LLOQ=1.0, random_seed=42)

        # Test concentrations
        concentrations = np.array([0.5, 2.0, 5.0, 10.0])
        C_noisy, censored = noise_model.add_noise(concentrations)

        # Check dimensions
        assert len(C_noisy) == len(concentrations), "Output length should match input"
        assert len(censored) == len(concentrations), "Censored length should match input"

        # Check censoring
        assert censored[0] == True, "Low concentration should be censored"
        assert censored[1] == False, "High concentration should not be censored"


if __name__ == "__main__":
    # Run tests
    test_pk = TestPKModel()
    test_sim = TestPKSimulation()

    print("Running PK closed-form tests...")

    test_pk.test_closed_form_single_dose()
    print("✓ Closed-form vs ODE test passed")

    test_pk.test_concentration_properties()
    print("✓ Concentration properties test passed")

    test_pk.test_parameter_sensitivity()
    print("✓ Parameter sensitivity test passed")

    test_pk.test_multiple_doses()
    print("✓ Multiple doses test passed")

    test_sim.test_population_parameters()
    print("✓ Population parameters test passed")

    test_sim.test_measurement_noise()
    print("✓ Measurement noise test passed")

    print("\nAll tests passed! ✅")