#!/usr/bin/env python3
"""
KAN (Kolmogorov-Arnold Network) Model for PK/PD Prediction

Implements KAN-based surrogate models for pharmacokinetic modeling:
- KAN-Direct: Predicts concentration directly from inputs
- KAN-Param: Predicts PK parameters, then uses PK equations
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Any, Tuple, Union
import numpy as np
from pathlib import Path
import pickle
import yaml


class KANLayer(nn.Module):
    """
    Kolmogorov-Arnold Network Layer

    Implements learnable 1D functions for each input dimension.
    """

    def __init__(self, in_features: int, out_features: int, grid_size: int = 5,
                 spline_order: int = 3, grid_range: Tuple[float, float] = (-1, 1)):
        """
        Initialize KAN layer.

        Args:
            in_features: Number of input features
            out_features: Number of output features
            grid_size: Size of the spline grid
            spline_order: Order of B-splines
            grid_range: Range for grid initialization
        """
        super(KANLayer, self).__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.grid_range = grid_range

        # Initialize grid points
        grid_min, grid_max = grid_range
        h = (grid_max - grid_min) / grid_size
        grid = torch.arange(-spline_order, grid_size + spline_order + 1) * h + grid_min
        self.register_buffer('grid', grid.expand(in_features, -1).contiguous())

        # Spline coefficients (learnable parameters)
        self.spline_coeff = nn.Parameter(
            torch.randn(in_features, out_features, grid_size + spline_order)
        )

        # Scaling factors
        self.scale = nn.Parameter(torch.ones(in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(in_features, out_features))

    def b_spline_basis(self, x: torch.Tensor, k: int, i: int) -> torch.Tensor:
        """
        Compute B-spline basis function.

        Args:
            x: Input values
            k: Spline order
            i: Grid point index

        Returns:
            Basis function values
        """
        if k == 0:
            # Base case: indicator function
            return ((x >= self.grid[i]) & (x < self.grid[i + 1])).float()
        else:
            # Recursive definition
            left = (x - self.grid[i]) / (self.grid[i + k] - self.grid[i] + 1e-8)
            right = (self.grid[i + k + 1] - x) / (self.grid[i + k + 1] - self.grid[i + 1] + 1e-8)

            return left * self.b_spline_basis(x, k - 1, i) + \
                   right * self.b_spline_basis(x, k - 1, i + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through KAN layer.

        Args:
            x: Input tensor [batch_size, in_features]

        Returns:
            Output tensor [batch_size, out_features]
        """
        batch_size = x.shape[0]

        # Expand x for all output features
        x_expanded = x.unsqueeze(-1).expand(-1, -1, self.out_features)  # [batch, in_features, out_features]

        # Compute spline basis for each input feature
        basis_values = []
        for i in range(self.in_features):
            x_i = x_expanded[:, i, :]  # [batch, out_features]
            bases = []
            for j in range(self.grid_size + self.spline_order):
                basis = self.b_spline_basis(x_i, self.spline_order, j)
                bases.append(basis)
            basis_i = torch.stack(bases, dim=-1)  # [batch, out_features, grid_size + spline_order]
            basis_values.append(basis_i)

        basis_values = torch.stack(basis_values, dim=1)  # [batch, in_features, out_features, grid_size + spline_order]

        # Apply spline coefficients
        coeff_expanded = self.spline_coeff.unsqueeze(0)  # [1, in_features, out_features, grid_size + spline_order]
        spline_output = torch.sum(basis_values * coeff_expanded, dim=-1)  # [batch, in_features, out_features]

        # Apply scaling and bias
        scale_expanded = self.scale.unsqueeze(0)  # [1, in_features, out_features]
        bias_expanded = self.bias.unsqueeze(0)  # [1, in_features, out_features]

        output = scale_expanded * spline_output + bias_expanded  # [batch, in_features, out_features]

        # Sum across input features
        output = torch.sum(output, dim=1)  # [batch, out_features]

        return output


class KAN(nn.Module):
    """
    Kolmogorov-Arnold Network

    Multi-layer KAN architecture.
    """

    def __init__(self, layer_dims: List[int], grid_size: int = 5,
                 spline_order: int = 3, grid_range: Tuple[float, float] = (-1, 1),
                 base_activation: str = 'silu'):
        """
        Initialize KAN network.

        Args:
            layer_dims: Dimensions of layers [input_dim, hidden_dims..., output_dim]
            grid_size: Size of spline grids
            spline_order: Order of B-splines
            grid_range: Range for grid initialization
            base_activation: Base activation function
        """
        super(KAN, self).__init__()

        self.layer_dims = layer_dims
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.grid_range = grid_range

        # Base activation
        if base_activation == 'silu':
            self.base_activation = nn.SiLU()
        elif base_activation == 'relu':
            self.base_activation = nn.ReLU()
        else:
            self.base_activation = nn.Identity()

        # KAN layers
        self.layers = nn.ModuleList()
        for i in range(len(layer_dims) - 1):
            layer = KANLayer(
                layer_dims[i], layer_dims[i + 1],
                grid_size=grid_size,
                spline_order=spline_order,
                grid_range=grid_range
            )
            self.layers.append(layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through KAN.

        Args:
            x: Input tensor

        Returns:
            Output tensor
        """
        for layer in self.layers[:-1]:
            x = layer(x)
            x = self.base_activation(x)

        # Last layer (no activation)
        x = self.layers[-1](x)
        return x


class KANDirect(nn.Module):
    """
    KAN-Direct: Predicts concentration directly from inputs.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize KAN-Direct model.

        Args:
            config: Model configuration
        """
        super(KANDirect, self).__init__()

        self.config = config
        kan_config = config['kan_direct']

        # Build layer dimensions
        layer_dims = [kan_config['input_dim']] + kan_config['hidden_dims'] + [kan_config['output_dim']]

        # KAN network
        self.kan = KAN(
            layer_dims=layer_dims,
            grid_size=config['model']['grid_size'],
            spline_order=config['model']['spline_order'],
            grid_range=config['model']['grid_range'],
            base_activation=config['model']['base_activation']
        )

        # Optional: embedding for categorical features
        self.sex_embedding = nn.Embedding(2, 2)  # 2 categories, 2-dim embedding

    def forward(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass.

        Args:
            features: Dictionary of feature tensors

        Returns:
            Predicted concentrations
        """
        # Collect and concatenate features
        feature_list = []

        # Time and continuous features
        time_features = ['time_log', 'dose_interval', 'dose_count', 'time_since_last_dose',
                        'weight', 'age', 't_min', 't_max', 'n_samples', 'c_mean', 'c_max']

        for key in time_features:
            if key in features:
                feature_list.append(features[key])

        # Categorical features
        if 'sex' in features:
            sex_embed = self.sex_embedding(features['sex'])
            feature_list.append(sex_embed)

        if not feature_list:
            raise ValueError("No valid features found")

        # Concatenate
        x = torch.cat(feature_list, dim=-1)

        # KAN forward pass
        output = self.kan(x)

        # Ensure positive output (concentrations)
        return F.softplus(output.squeeze(-1))


class KANParam(nn.Module):
    """
    KAN-Param: Predicts PK parameters, then uses PK equations.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize KAN-Param model.

        Args:
            config: Model configuration
        """
        super(KANParam, self).__init__()

        self.config = config
        kan_config = config['kan_param']

        # Build layer dimensions
        layer_dims = [kan_config['input_dim']] + kan_config['hidden_dims'] + [kan_config['output_dim']]

        # KAN network for parameter prediction
        self.kan = KAN(
            layer_dims=layer_dims,
            grid_size=config['model']['grid_size'],
            spline_order=config['model']['spline_order'],
            grid_range=config['model']['grid_range'],
            base_activation=config['model']['base_activation']
        )

        # Optional: embedding for categorical features
        self.sex_embedding = nn.Embedding(2, 2)

    def forward(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass: predict PK parameters, then compute concentrations.

        Args:
            features: Dictionary of feature tensors

        Returns:
            Predicted concentrations
        """
        # Collect covariate features for parameter prediction
        covariate_features = ['weight', 'age']

        feature_list = []
        for key in covariate_features:
            if key in features:
                feature_list.append(features[key])

        # Categorical features
        if 'sex' in features:
            sex_embed = self.sex_embedding(features['sex'])
            feature_list.append(sex_embed)

        if not feature_list:
            raise ValueError("No covariate features found")

        # Concatenate covariates
        covariates = torch.cat(feature_list, dim=-1)

        # Predict PK parameters: [CL, V, Ka]
        params = self.kan(covariates)  # [batch, 3]

        # Ensure positive parameters
        CL, V, Ka = F.softplus(params[:, 0]), F.softplus(params[:, 1]), F.softplus(params[:, 2])

        # Get time and dose information
        times = features.get('time', torch.zeros_like(CL))
        dose_amounts = features.get('dose_amount', torch.full_like(CL, 100.0))

        # Compute concentrations using PK model
        concentrations = self._compute_concentration(CL, V, Ka, times, dose_amounts)

        return concentrations

    def _compute_concentration(self, CL: torch.Tensor, V: torch.Tensor, Ka: torch.Tensor,
                              times: torch.Tensor, doses: torch.Tensor) -> torch.Tensor:
        """
        Compute concentration using PK equations.

        Simplified: single dose, closed-form solution.
        """
        ke = CL / V
        F = 0.8  # bioavailability

        # Avoid division by zero and numerical issues
        ke_safe = torch.clamp(ke, min=1e-6)
        Ka_safe = torch.clamp(Ka, min=1e-6)

        # Closed-form solution for single oral dose
        t = torch.clamp(times, min=0)

        # Handle Ka ≈ ke case
        ka_minus_ke = Ka_safe - ke_safe
        mask = torch.abs(ka_minus_ke) < 1e-6

        # General case
        factor = F * doses * Ka_safe / (V * ka_minus_ke)
        exp_ke = torch.exp(-ke_safe * t)
        exp_ka = torch.exp(-Ka_safe * t)

        C_general = factor * (exp_ke - exp_ka)

        # Special case (Ka ≈ ke)
        factor_special = F * doses * Ka_safe / (V * ke_safe)
        C_special = factor_special * t * torch.exp(-ke_safe * t)

        # Combine
        concentrations = torch.where(mask, C_special, C_general)

        # Ensure non-negative
        return torch.clamp(concentrations, min=0)


class KANTrainer:
    """
    Trainer for KAN models.
    """

    def __init__(self, model: nn.Module, config: Dict[str, Any], device: str = 'cpu'):
        """
        Initialize trainer.

        Args:
            model: KAN model
            config: Training configuration
            device: Device to train on
        """
        self.model = model
        self.model.to(device)
        self.config = config
        self.device = device

        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )

        # Loss function
        self.loss_fn = nn.MSELoss()

        # L1 regularization for sparsity
        self.lambda_l1 = config.get('regularization', {}).get('lambda_l1', 1e-4)

    def compute_regularization_loss(self) -> torch.Tensor:
        """Compute regularization loss for KAN layers."""
        reg_loss = 0.0

        for module in self.model.modules():
            if isinstance(module, KANLayer):
                # L1 regularization on spline coefficients
                reg_loss += self.lambda_l1 * torch.sum(torch.abs(module.spline_coeff))

        return reg_loss

    def train_epoch(self, dataloader: torch.utils.data.DataLoader) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0

        for features, targets in dataloader:
            targets = targets.to(self.device)

            self.optimizer.zero_grad()
            predictions = self.model(features)
            loss = self.loss_fn(predictions, targets)

            # Add regularization
            reg_loss = self.compute_regularization_loss()
            total_loss_batch = loss + reg_loss

            total_loss_batch.backward()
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


def create_kan_model(config: Dict[str, Any]) -> nn.Module:
    """
    Factory function to create KAN model based on config.

    Args:
        config: Model configuration

    Returns:
        KAN model instance
    """
    variant = config['model']['variant']

    if variant == 'kan_direct':
        # Set input dimension based on features
        config['model']['kan_direct']['input_dim'] = 13  # Pre-calculated
        return KANDirect(config)
    elif variant == 'kan_param':
        config['model']['kan_param']['input_dim'] = 4  # weight, age, sex_embed
        return KANParam(config)
    else:
        raise ValueError(f"Unknown KAN variant: {variant}")


def main():
    """Main training function."""
    import argparse
    from src.data.dataset import create_data_loaders

    parser = argparse.ArgumentParser(description="Train KAN model")
    parser.add_argument("--config", type=str, default="configs/train_kan.yaml",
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
        model_type='kan'
    )

    # Create model
    model = create_kan_model(config)

    # Create trainer
    trainer = KANTrainer(model, config, device=args.device)

    # Train
    print("Starting KAN training...")
    # For now, just test one epoch
    train_loss = trainer.train_epoch(loaders['train'])
    val_metrics = trainer.validate(loaders['val'])

    print(f"Single epoch - Train Loss: {train_loss:.4f}, Val Loss: {val_metrics['loss']:.4f}")

    # Save model
    trainer.save_model()
    print("Model saved")


if __name__ == "__main__":
    main()