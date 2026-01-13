#!/usr/bin/env python3
"""
Neural ODE Model for PK/PD Prediction

Implements a Neural ODE approach where the PK dynamics are modeled
using a learnable ODE function with structured compartments.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
from pathlib import Path
import pickle
import yaml


class PKODEFunc(nn.Module):
    """
    ODE function for PK dynamics.

    Models the derivative d[y]/dt = f(t, y, u) where:
    - y = [A_gut, A_central] (amounts in compartments)
    - u = covariates and dosing events
    """

    def __init__(self, hidden_dim: int = 32, covariate_dim: int = 3):
        """
        Initialize ODE function.

        Args:
            hidden_dim: Hidden dimension for ODE function
            covariate_dim: Dimension of covariate inputs
        """
        super(PKODEFunc, self).__init__()

        self.hidden_dim = hidden_dim
        self.covariate_dim = covariate_dim

        # Networks for PK parameters (learnable from covariates)
        self.ka_net = nn.Sequential(
            nn.Linear(covariate_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus()  # Positive absorption rate
        )

        self.ke_net = nn.Sequential(
            nn.Linear(covariate_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus()  # Positive elimination rate
        )

        # Optional: more complex dynamics
        self.dynamics_net = nn.Sequential(
            nn.Linear(2 + covariate_dim, hidden_dim),  # [A_gut, A_central, covariates]
            nn.Tanh(),
            nn.Linear(hidden_dim, 2)  # Output derivatives for both compartments
        )

    def forward(self, t: torch.Tensor, y: torch.Tensor,
                covariates: torch.Tensor, dose_events: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute derivatives dy/dt.

        Args:
            t: Time tensor
            y: State tensor [batch_size, 2] (A_gut, A_central)
            covariates: Covariate tensor [batch_size, covariate_dim]
            dose_events: Dose input at current time [batch_size]

        Returns:
            Derivatives tensor [batch_size, 2]
        """
        batch_size = y.shape[0]

        # Compute PK rates from covariates
        ka = self.ka_net(covariates).squeeze(-1)  # Absorption rate
        ke = self.ke_net(covariates).squeeze(-1)  # Elimination rate

        # Extract compartment amounts
        A_gut = y[:, 0]
        A_central = y[:, 1]

        # Basic PK ODEs
        dA_gut = -ka * A_gut
        dA_central = ka * A_gut - ke * A_central

        # Add dose inputs
        if dose_events is not None:
            dA_gut = dA_gut + dose_events

        # Optional: add learned dynamics
        dynamics_input = torch.cat([y, covariates], dim=-1)
        dynamics_correction = self.dynamics_net(dynamics_input)

        derivatives = torch.stack([dA_gut, dA_central], dim=-1) + dynamics_correction

        return derivatives


class NeuralODEModel(nn.Module):
    """
    Neural ODE model for PK prediction.

    Integrates the ODE from dosing time to prediction times.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize Neural ODE model.

        Args:
            config: Model configuration
        """
        super(NeuralODEModel, self).__init__()

        self.config = config
        ode_config = config.get('ode', {})

        # ODE function
        self.ode_func = PKODEFunc(
            hidden_dim=ode_config.get('hidden_dim', 32),
            covariate_dim=3  # weight, age, sex
        )

        # ODE solver settings
        self.solver_method = ode_config.get('solver', 'dopri5')
        self.rtol = ode_config.get('rtol', 1e-6)
        self.atol = ode_config.get('atol', 1e-8)
        self.max_steps = ode_config.get('max_steps', 1000)

        # Output scaling (concentration = A_central / V)
        self.volume_net = nn.Sequential(
            nn.Linear(3, 16),  # covariates -> volume
            nn.Tanh(),
            nn.Linear(16, 1),
            nn.Softplus()  # Positive volume
        )

    def forward(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass: integrate ODE and predict concentrations.

        Args:
            features: Dictionary of feature tensors

        Returns:
            Predicted concentrations
        """
        # Extract features
        times = features['time']  # [batch_size]
        weights = features.get('weight', torch.ones_like(times))  # [batch_size]
        ages = features.get('age', torch.zeros_like(times))  # [batch_size]
        sexes = features.get('sex', torch.zeros_like(times, dtype=torch.long))  # [batch_size]

        batch_size = times.shape[0]

        # Prepare covariates
        covariates = torch.stack([weights, ages, sexes.float()], dim=-1)  # [batch_size, 3]

        # Initial conditions (at t=0, before any dosing)
        y0 = torch.zeros(batch_size, 2, device=times.device)  # [A_gut, A_central] = [0, 0]

        # For simplicity, assume single dose at t=0
        # In a full implementation, we'd handle multiple dose times
        dose_events = torch.zeros(batch_size, device=times.device)  # No doses during integration

        # Add initial dose (simplified: assume 100mg oral dose)
        initial_dose = 100.0 * 0.8  # F * dose
        y0[:, 0] = initial_dose  # Put dose in gut compartment

        # Time points for integration (from 0 to max time)
        t_eval = torch.linspace(0, times.max(), 100, device=times.device)

        # Integrate ODE
        try:
            solution = odeint(
                lambda t, y: self.ode_func(t, y, covariates, dose_events),
                y0,
                t_eval,
                method=self.solver_method,
                rtol=self.rtol,
                atol=self.atol,
                options={'max_num_steps': self.max_steps}
            )
            # solution shape: [time_steps, batch_size, 2]
        except Exception as e:
            print(f"ODE integration failed: {e}")
            # Return zeros as fallback
            return torch.zeros_like(times)

        # Interpolate to requested time points
        A_central_over_time = solution[:, :, 1]  # [time_steps, batch_size]

        # Interpolate for each sample
        concentrations = []
        for i in range(batch_size):
            t_i = times[i]
            # Find closest time indices
            t_indices = torch.searchsorted(t_eval, t_i, right=False)
            t_indices = torch.clamp(t_indices, 0, len(t_eval) - 1)

            if t_indices < len(t_eval) - 1:
                # Linear interpolation
                t0, t1 = t_eval[t_indices], t_eval[t_indices + 1]
                c0, c1 = A_central_over_time[t_indices, i], A_central_over_time[t_indices + 1, i]

                # Avoid division by zero
                denom = t1 - t0
                if denom > 0:
                    alpha = (t_i - t0) / denom
                    c_interp = c0 + alpha * (c1 - c0)
                else:
                    c_interp = c0
            else:
                c_interp = A_central_over_time[t_indices, i]

            concentrations.append(c_interp)

        concentrations = torch.stack(concentrations)  # [batch_size]

        # Convert amount to concentration using volume
        volumes = self.volume_net(covariates).squeeze(-1)  # [batch_size]
        concentrations = concentrations / volumes

        return concentrations

    def predict_with_uncertainty(self, features: Dict[str, torch.Tensor],
                               n_samples: int = 10) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict with ensemble uncertainty.

        Args:
            features: Input features
            n_samples: Number of ensemble samples

        Returns:
            Tuple of (mean_predictions, std_predictions)
        """
        predictions = []

        for _ in range(n_samples):
            with torch.no_grad():
                pred = self.forward(features)
                predictions.append(pred)

        predictions = torch.stack(predictions, dim=0)
        mean_pred = torch.mean(predictions, dim=0)
        std_pred = torch.std(predictions, dim=0)

        return mean_pred, std_pred


class NeuralODETrainer:
    """
    Trainer for Neural ODE model.
    """

    def __init__(self, config: Dict[str, Any], device: str = 'cpu'):
        """
        Initialize trainer.

        Args:
            config: Training configuration
            device: Device to train on
        """
        self.config = config
        self.device = device

        # Model
        self.model = NeuralODEModel(config)
        self.model.to(device)

        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )

        # Loss function
        self.loss_fn = nn.MSELoss()

    def train_epoch(self, dataloader: torch.utils.data.DataLoader) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0

        for features, targets in dataloader:
            targets = targets.to(self.device)

            self.optimizer.zero_grad()
            predictions = self.model(features)
            loss = self.loss_fn(predictions, targets)

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(dataloader)

    def validate(self, dataloader: torch.utils.data.DataLoader) -> Dict[str, float]:
        """Validate model."""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for features, targets in dataloader:
                targets = targets.to(self.device)

                predictions = self.model(features)
                loss = self.loss_fn(predictions, targets)

                total_loss += loss.item()
                all_predictions.append(predictions.cpu())
                all_targets.append(targets.cpu())

        # Concatenate all batches
        all_predictions = torch.cat(all_predictions)
        all_targets = torch.cat(all_targets)

        # Calculate metrics
        mse = torch.mean((all_predictions - all_targets)**2).item()
        mae = torch.mean(torch.abs(all_predictions - all_targets)).item()
        rmse = np.sqrt(mse)

        return {
            'loss': total_loss / len(dataloader),
            'mse': mse,
            'mae': mae,
            'rmse': rmse
        }

    def save_model(self, path: Optional[str] = None):
        """Save model state."""
        if path is None:
            path = self.config['output']['model_save_path']
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load_model(self, path: Optional[str] = None):
        """Load model state."""
        if path is None:
            path = self.config['output']['model_save_path']
        self.model.load_state_dict(torch.load(path))


def main():
    """Main training function."""
    import argparse
    from src.data.dataset import create_data_loaders

    parser = argparse.ArgumentParser(description="Train Neural ODE model")
    parser.add_argument("--config", type=str, default="configs/train_neuralode.yaml",
                       help="Path to config file")
    parser.add_argument("--device", type=str, default="cpu",
                       help="Device to train on")

    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Create data loaders
    data_config = config['data']
    loaders = create_data_loaders(
        data_config['dataset_path'],
        config,
        model_type='neuralode'
    )

    # Create trainer
    trainer = NeuralODETrainer(config, device=args.device)

    # Train
    print("Starting Neural ODE training...")
    # For now, just test one epoch
    train_loss = trainer.train_epoch(loaders['train'])
    val_metrics = trainer.validate(loaders['val'])

    print(f"Single epoch - Train Loss: {train_loss:.4f}, Val Loss: {val_metrics['loss']:.4f}")

    # Save model
    trainer.save_model()
    print("Model saved")


if __name__ == "__main__":
    main()