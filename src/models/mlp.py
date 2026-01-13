#!/usr/bin/env python3
"""
MLP Baseline Model for PK/PD Prediction

Implements a multi-layer perceptron that predicts drug concentrations
from time, covariates, and dosing regimen features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
from pathlib import Path
import pickle
import yaml


class MLPModel(nn.Module):
    """
    Multi-layer perceptron for PK concentration prediction.

    Features:
    - Time (log-transformed)
    - Covariates (weight, age, sex)
    - Regimen features (dose interval, count, time since last dose)
    - Subject-level statistics
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize MLP model.

        Args:
            config: Model configuration
        """
        super(MLPModel, self).__init__()

        self.config = config
        model_config = config['model']

        # Architecture
        self.hidden_dims = model_config['hidden_dims']
        self.dropout_rate = model_config.get('dropout', 0.1)
        self.activation_name = model_config.get('activation', 'relu')

        # Output activation
        self.output_activation_name = model_config.get('output_activation', 'softplus')

        # Get activation functions
        self.activation = self._get_activation(self.activation_name)
        self.output_activation = self._get_activation(self.output_activation_name)

        # Build layers
        self.layers = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        # Input dimension will be determined from features
        self.input_dim = None  # Set during forward pass
        self.output_dim = 1

        # Embedding for categorical features
        self.sex_embedding = None  # Will be set based on data

        # Pre-build layers with expected input dimension
        # 11 continuous + 2 embedded = 13 features
        expected_input_dim = 13
        self._build_layers(expected_input_dim)

    def _get_activation(self, name: str) -> nn.Module:
        """Get activation function by name."""
        activations = {
            'relu': nn.ReLU(),
            'tanh': nn.Tanh(),
            'sigmoid': nn.Sigmoid(),
            'softplus': nn.Softplus(),
            'elu': nn.ELU(),
            'leaky_relu': nn.LeakyReLU(0.1)
        }
        return activations.get(name.lower(), nn.ReLU())

    def _build_layers(self, input_dim: int):
        """Build MLP layers based on input dimension."""
        if self.input_dim is not None and self.input_dim == input_dim:
            return  # Already built

        self.input_dim = input_dim

        # Input layer
        self.layers.append(nn.Linear(input_dim, self.hidden_dims[0]))

        # Hidden layers
        for i in range(len(self.hidden_dims) - 1):
            self.layers.append(nn.Linear(self.hidden_dims[i], self.hidden_dims[i+1]))

        # Output layer
        self.layers.append(nn.Linear(self.hidden_dims[-1], self.output_dim))

        # Dropout layers
        for _ in self.hidden_dims:
            self.dropouts.append(nn.Dropout(self.dropout_rate))
        self.dropouts.append(nn.Dropout(0.0))  # No dropout on output

    def forward(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass.

        Args:
            features: Dictionary of feature tensors

        Returns:
            Predicted concentrations
        """
        # Collect all feature tensors
        feature_tensors = []

        # Continuous features
        continuous_keys = ['time_log', 'weight', 'age', 'dose_interval',
                          'dose_count', 'time_since_last_dose',
                          't_min', 't_max', 'n_samples', 'c_mean', 'c_max']

        for key in continuous_keys:
            if key in features:
                feature_tensors.append(features[key])

        # Handle categorical features
        if 'sex' in features:
            if self.sex_embedding is None:
                # Initialize embedding layer (2 categories: M/F)
                self.sex_embedding = nn.Embedding(2, 2)  # 2 categories, 2-dim embedding
                # Move to same device as input
                self.sex_embedding = self.sex_embedding.to(features['sex'].device)
            sex_embed = self.sex_embedding(features['sex'])
            feature_tensors.append(sex_embed)

        if not feature_tensors:
            raise ValueError("No valid features found")

        # Concatenate all features along the last dimension
        try:
            x = torch.cat(feature_tensors, dim=-1)
        except RuntimeError as e:
            print(f"Error concatenating features: {e}")
            print(f"Feature shapes: {[t.shape for t in feature_tensors]}")
            print(f"Feature dtypes: {[t.dtype for t in feature_tensors]}")
            raise

        # Build layers if needed
        self._build_layers(x.shape[-1])

        # Forward pass through hidden layers
        for i, (layer, dropout) in enumerate(zip(self.layers[:-1], self.dropouts[:-1])):
            x = layer(x)
            x = self.activation(x)
            x = dropout(x)

        # Output layer
        x = self.layers[-1](x)
        if self.output_activation is not None:
            x = self.output_activation(x)

        return x.squeeze(-1)

    def predict_with_uncertainty(self, features: Dict[str, torch.Tensor],
                               n_samples: int = 50) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict with MC dropout uncertainty.

        Args:
            features: Input features
            n_samples: Number of MC samples

        Returns:
            Tuple of (mean_predictions, std_predictions)
        """
        self.train()  # Enable dropout

        predictions = []
        for _ in range(n_samples):
            with torch.no_grad():
                pred = self.forward(features)
                predictions.append(pred)

        predictions = torch.stack(predictions, dim=0)
        mean_pred = torch.mean(predictions, dim=0)
        std_pred = torch.std(predictions, dim=0)

        return mean_pred, std_pred


class MLPTrainer:
    """
    Trainer for MLP model with training loop and evaluation.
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
        self.model = MLPModel(config)
        self.model.to(device)

        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )

        # Loss function
        self.loss_fn = self._get_loss_function(config['training']['loss_function'])

        # Learning rate scheduler (optional)
        self.scheduler = None
        if 'lr_scheduler' in config['training']:
            scheduler_config = config['training']['lr_scheduler']
            if scheduler_config['type'] == 'step':
                self.scheduler = torch.optim.lr_scheduler.StepLR(
                    self.optimizer, step_size=scheduler_config['step_size'],
                    gamma=scheduler_config['gamma'])

    def _get_loss_function(self, loss_name: str) -> nn.Module:
        """Get loss function by name."""
        if loss_name == 'mse':
            return nn.MSELoss()
        elif loss_name == 'mse_log':
            # MSE on log-transformed concentrations
            def mse_log_loss(y_pred, y_true):
                y_pred_safe = torch.clamp(y_pred, min=1e-6)
                y_true_safe = torch.clamp(y_true, min=1e-6)
                return torch.mean((torch.log(y_pred_safe) - torch.log(y_true_safe))**2)
            return mse_log_loss
        elif loss_name == 'mae':
            return nn.L1Loss()
        else:
            return nn.MSELoss()

    def train_epoch(self, dataloader: torch.utils.data.DataLoader) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0

        for features, targets in dataloader:
            # Move to device
            targets = targets.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            predictions = self.model(features)
            loss = self.loss_fn(predictions, targets)

            # Backward pass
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

        # Log concentration metrics
        pred_log = torch.log(torch.clamp(all_predictions, min=1e-6))
        target_log = torch.log(torch.clamp(all_targets, min=1e-6))
        mse_log = torch.mean((pred_log - target_log)**2).item()

        return {
            'loss': total_loss / len(dataloader),
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'mse_log': mse_log
        }

    def train(self, train_loader: torch.utils.data.DataLoader,
              val_loader: torch.utils.data.DataLoader) -> Dict[str, List[float]]:
        """
        Full training loop.

        Args:
            train_loader: Training dataloader
            val_loader: Validation dataloader

        Returns:
            Training history
        """
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_mse': [],
            'val_mae': [],
            'val_rmse': [],
            'val_mse_log': []
        }

        best_val_loss = float('inf')
        patience_counter = 0
        patience = self.config['training']['early_stopping_patience']

        for epoch in range(self.config['training']['epochs']):
            # Train
            train_loss = self.train_epoch(train_loader)
            history['train_loss'].append(train_loss)

            # Validate
            val_metrics = self.validate(val_loader)
            for key, value in val_metrics.items():
                history_key = f'val_{key}' if not key.startswith('val_') else key
                history[history_key].append(value)

            # Learning rate scheduling
            if self.scheduler is not None:
                self.scheduler.step()

            # Early stopping
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                patience_counter = 0
                # Save best model
                self.save_model()
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

            # Print progress
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1:3d}: Train Loss={train_loss:.4f}, "
                      f"Val Loss={val_metrics['loss']:.4f}, "
                      f"Val RMSE={val_metrics['rmse']:.4f}")

        return history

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

    parser = argparse.ArgumentParser(description="Train MLP model")
    parser.add_argument("--config", type=str, default="configs/train_mlp.yaml",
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
        model_type='mlp'
    )

    # Create trainer
    trainer = MLPTrainer(config, device=args.device)

    # Train
    print("Starting MLP training...")
    history = trainer.train(loaders['train'], loaders['val'])

    # Save results
    results = {
        'config': config,
        'history': history,
        'final_metrics': trainer.validate(loaders['test'])
    }

    output_path = Path(config['output']['results_save_path'])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'wb') as f:
        pickle.dump(results, f)

    print(f"Training completed. Results saved to {output_path}")
    print(f"Final test metrics: {results['final_metrics']}")


if __name__ == "__main__":
    main()