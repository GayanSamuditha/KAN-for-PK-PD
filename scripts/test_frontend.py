#!/usr/bin/env python3
"""
Test script for the Streamlit frontend.

This script verifies that the frontend can be imported and initialized.
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

def test_frontend_import():
    """Test that frontend modules can be imported."""
    try:
        from frontend.app import main
        print("✅ Frontend app imported successfully")
        return True
    except ImportError as e:
        print(f"❌ Frontend import failed: {e}")
        return False
    except Exception as e:
        print(f"❌ Frontend error: {e}")
        return False

def test_dependencies():
    """Test that required dependencies are available."""
    dependencies = ['plotly', 'pandas', 'numpy']  # streamlit tested separately

    missing = []
    for dep in dependencies:
        try:
            __import__(dep)
            print(f"✅ {dep} available")
        except ImportError:
            print(f"❌ {dep} missing")
            missing.append(dep)

    # Test streamlit separately
    try:
        import streamlit
        print(f"✅ streamlit available (v{streamlit.__version__})")
    except ImportError:
        print("❌ streamlit missing")
        missing.append('streamlit')

    return len(missing) == 0

def test_data_generation():
    """Test that data generation components work."""
    try:
        from data.simulate import PopulationSimulator
        print("✅ PopulationSimulator imported successfully")

        # Test with minimal config
        config = {
            "population": {"CL_pop": 10.0, "V_pop": 50.0, "Ka_pop": 1.5, "F": 0.8},
            "variability": {"omega_CL": 0.3, "omega_V": 0.2, "omega_Ka": 0.5},
            "covariates": {
                "weight": {"mean": 70.0, "std": 15.0, "min": 40.0, "max": 120.0},
                "age": {"mean": 45.0, "std": 15.0, "min": 18.0, "max": 80.0},
                "sex_ratio": 0.5
            },
            "covariate_effects": {"CL_weight_power": 0.75, "V_weight_power": 1.0},
            "noise": {"sigma_p": 0.15, "sigma_a": 0.5, "LLOQ": 1.0},
            "dosing": {"regimens": {"single_dose": {"doses": [100.0], "times": [0.0]}}},
            "sampling": [1.0, 4.0, 12.0, 24.0],  # sparse sampling schedule
            "sampling_extra": {"time_jitter": 0.1, "missing_rate": 0.2},
            "dataset": {"n_subjects": 10, "random_seed": 42}
        }

        simulator = PopulationSimulator(config)
        dataset = simulator.generate_dataset()

        print(f"✅ Data generation successful: {len(dataset)} samples from {dataset['subject_id'].nunique()} subjects")
        return True

    except Exception as e:
        print(f"❌ Data generation failed: {e}")
        return False

def main():
    """Run all frontend tests."""
    print("🧪 Testing KAN for PK/PD Frontend")
    print("=" * 50)

    # Test dependencies
    print("\n📦 Testing dependencies...")
    deps_ok = test_dependencies()

    # Test imports
    print("\n📥 Testing imports...")
    imports_ok = test_frontend_import()

    # Test data generation
    print("\n🧬 Testing data generation...")
    data_ok = test_data_generation()

    # Summary
    print("\n" + "=" * 50)
    if all([deps_ok, imports_ok, data_ok]):
        print("🎉 All tests passed! Frontend is ready.")
        print("\n🚀 To launch the web interface:")
        print("   ./scripts/run_frontend.sh")
        print("   # or")
        print("   streamlit run src/frontend/app.py")
        return 0
    else:
        print("❌ Some tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    exit(main())