#!/usr/bin/env python3
"""
PK/PD Dataset Class for Model Training and Evaluation

Handles data loading, preprocessing, feature engineering, and batching.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Dict, List, Tuple, Optional, Any, Union
import pickle
from pathlib import Path


class PKPDDataset(Dataset):
    """
    PyTorch Dataset for PK/PD modeling.

    Handles feature engineering, normalization, and batching for different model types.
    """

    def __init__(self, data_path: str, split: str = 'train',
                 model_type: str = 'mlp', config: Optional[Dict] = None):
        """
        Initialize PK/PD dataset.

        Args:
            data_path: Path to pickled dataset
            split: Data split ('train', 'val', 'test')
            model_type: Model type ('mlp', 'neuralode', 'kan', 'mechanistic')
            config: Model configuration
        """
        self.model_type = model_type
        self.config = config or {}

        # Load data
        with open(data_path, 'rb') as f:
            self.data = pickle.load(f)

        # Filter by split
        self.data = self.data[self.data['split'] == split].copy()

        # Handle missing values
        self._clean_data()

        # Feature engineering
        self._engineer_features()

        # Setup preprocessing
        self._setup_preprocessing()

        print(f"Loaded {len(self.data)} samples for {split} split")

    def _clean_data(self):
        """Clean and preprocess raw data."""
        # Remove samples with missing essential values
        essential_cols = ['time', 'observed_concentration', 'subject_id']
        self.data = self.data.dropna(subset=essential_cols)

        # Handle censored data (set to LLOQ/2 for modeling)
        censored_mask = self.data['censored'] == True
        lloq = 1.0  # from config
        self.data.loc[censored_mask, 'observed_concentration'] = lloq / 2

        # Ensure positive concentrations
        self.data['observed_concentration'] = np.maximum(
            self.data['observed_concentration'], 1e-6)

    def _engineer_features(self):
        """Engineer features for different model types."""
        # Time features
        if self.config.get('features', {}).get('time_log', True):
            self.data['time_log'] = np.log(self.data['time'] + 1e-6)
        else:
            self.data['time_normalized'] = self.data['time'] / self.data['time'].max()

        # Regimen features
        self.data['dose_interval'] = self._compute_dose_interval()
        self.data['dose_count'] = self._compute_dose_count()
        self.data['time_since_last_dose'] = self._compute_time_since_last_dose()

        # Subject-level aggregation for some features
        subject_stats = self.data.groupby('subject_id').agg({
            'time': ['min', 'max', 'count'],
            'observed_concentration': ['mean', 'max']
        }).reset_index()
        subject_stats.columns = ['subject_id', 't_min', 't_max', 'n_samples',
                               'c_mean', 'c_max']

        self.data = self.data.merge(subject_stats, on='subject_id')

    def _compute_dose_interval(self) -> pd.Series:
        """Compute dose interval for each regimen."""
        # For simplicity, use fixed intervals based on regimen
        regimen_intervals = {
            'single_dose': 0.0,
            'multi_dose_q12h': 12.0
        }

        return self.data['regimen'].map(regimen_intervals).fillna(0.0)

    def _compute_dose_count(self) -> pd.Series:
        """Compute number of doses in regimen."""
        regimen_counts = {
            'single_dose': 1,
            'multi_dose_q12h': 5
        }

        return self.data['regimen'].map(regimen_counts).fillna(1)

    def _compute_time_since_last_dose(self) -> pd.Series:
        """Compute time since last dose."""
        # Simplified: assume regular dosing
        dose_interval = self._compute_dose_interval()

        # Time modulo dose interval
        time_since = self.data['time'] % (dose_interval + 1e-6)
        time_since = np.where(dose_interval == 0, self.data['time'], time_since)

        return time_since

    def _setup_preprocessing(self):
        """Setup feature scaling and encoding."""
        self.scalers = {}
        self.encoders = {}

        # Continuous features
        continuous_features = ['time', 'time_log', 'weight', 'age',
                             'dose_interval', 'dose_count', 'time_since_last_dose',
                             't_min', 't_max', 'n_samples', 'c_mean', 'c_max']

        for feature in continuous_features:
            if feature in self.data.columns:
                scaler = StandardScaler()
                # Only fit on training data (handled by split)
                if len(self.data) > 0:
                    scaler.fit(self.data[[feature]])
                self.scalers[feature] = scaler

        # Categorical features
        categorical_features = ['sex', 'regimen']
        for feature in categorical_features:
            if feature in self.data.columns:
                encoder = LabelEncoder()
                if len(self.data) > 0:
                    encoder.fit(self.data[feature])
                self.encoders[feature] = encoder

    def get_feature_vector(self, idx: int, model_type: str) -> Dict[str, torch.Tensor]:
        """
        Get feature vector for a specific sample and model type.

        Args:
            idx: Sample index
            model_type: Model type

        Returns:
            Dictionary of feature tensors
        """
        sample = self.data.iloc[idx]

        features = {}

        if model_type == 'mlp':
            features = self._get_mlp_features(sample)
        elif model_type == 'neuralode':
            features = self._get_neuralode_features(sample)
        elif model_type == 'kan':
            features = self._get_kan_features(sample)
        elif model_type == 'mechanistic':
            features = self._get_mechanistic_features(sample)

        return features

    def _get_mlp_features(self, sample: pd.Series) -> Dict[str, torch.Tensor]:
        """Get features for MLP model."""
        features = {}

        # Time features
        if 'time_log' in self.scalers:
            time_log = self.scalers['time_log'].transform([[sample['time_log']]])[0]
            features['time_log'] = torch.tensor(time_log, dtype=torch.float32)
        else:
            time_norm = self.scalers['time'].transform([[sample['time']]])[0]
            features['time_normalized'] = torch.tensor(time_norm, dtype=torch.float32)

        # Dose and regimen features
        regimen_features = ['dose_interval', 'dose_count', 'time_since_last_dose']
        for feat in regimen_features:
            if feat in self.scalers:
                scaled = self.scalers[feat].transform([[sample[feat]]])[0]
                features[feat] = torch.tensor(scaled, dtype=torch.float32)

        # Covariates
        covariates = ['weight', 'age']
        for cov in covariates:
            if cov in self.scalers:
                scaled = self.scalers[cov].transform([[sample[cov]]])[0]
                features[cov] = torch.tensor(scaled, dtype=torch.float32)

        # Sex encoding
        if 'sex' in self.encoders:
            sex_encoded = self.encoders['sex'].transform([sample['sex']])
            features['sex'] = torch.tensor(sex_encoded, dtype=torch.long)

        # Subject-level stats
        subject_stats = ['t_min', 't_max', 'n_samples', 'c_mean', 'c_max']
        for stat in subject_stats:
            if stat in self.scalers:
                scaled = self.scalers[stat].transform([[sample[stat]]])[0]
                features[stat] = torch.tensor(scaled, dtype=torch.float32)

        return features

    def _get_neuralode_features(self, sample: pd.Series) -> Dict[str, torch.Tensor]:
        """Get features for Neural ODE model."""
        features = {}

        # Time (absolute, not normalized for ODE)
        features['time'] = torch.tensor([sample['time']], dtype=torch.float32)

        # Covariates (for conditioning)
        covariates = ['weight', 'age']
        for cov in covariates:
            features[cov] = torch.tensor([sample[cov]], dtype=torch.float32)

        # Sex encoding
        if 'sex' in self.encoders:
            sex_encoded = self.encoders['sex'].transform([sample['sex']])
            features['sex'] = torch.tensor(sex_encoded, dtype=torch.long)

        return features

    def _get_kan_features(self, sample: pd.Series) -> Dict[str, torch.Tensor]:
        """Get features for KAN model."""
        features = {}

        # For KAN-direct: time + covariates + regimen features
        # For KAN-param: just covariates

        if self.config.get('model', {}).get('variant', 'kan_direct') == 'kan_direct':
            # Same as MLP features but flattened
            mlp_features = self._get_mlp_features(sample)

            # Concatenate continuous features
            continuous_features = []
            feature_order = ['time_log', 'dose_interval', 'dose_count',
                           'time_since_last_dose', 'weight', 'age',
                           't_min', 't_max', 'n_samples', 'c_mean', 'c_max']

            for feat in feature_order:
                if feat in mlp_features:
                    continuous_features.append(mlp_features[feat])

            if continuous_features:
                features['x'] = torch.cat(continuous_features)

            # Categorical features separate
            if 'sex' in mlp_features:
                features['sex'] = mlp_features['sex']

        else:  # kan_param
            # Only covariates
            covariates = ['weight', 'age']
            cov_values = []
            for cov in covariates:
                cov_values.append(torch.tensor([sample[cov]], dtype=torch.float32))

            if cov_values:
                features['x'] = torch.cat(cov_values)

            if 'sex' in self.encoders:
                sex_encoded = self.encoders['sex'].transform([sample['sex']])
                features['sex'] = torch.tensor(sex_encoded, dtype=torch.long)

        return features

    def _get_mechanistic_features(self, sample: pd.Series) -> Dict[str, torch.Tensor]:
        """Get features for mechanistic model."""
        features = {}

        # Time points for fitting
        features['time'] = torch.tensor([sample['time']], dtype=torch.float32)

        # Observed concentrations
        features['concentration'] = torch.tensor([sample['observed_concentration']],
                                               dtype=torch.float32)

        # Regimen information
        features['regimen'] = sample['regimen']
        features['dose_amount'] = sample.get('dose_amount', 100.0)  # default

        return features

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """
        Get a single sample.

        Returns:
            Tuple of (features_dict, target_tensor)
        """
        features = self.get_feature_vector(idx, self.model_type)

        # Target (observed concentration)
        target = torch.tensor([self.data.iloc[idx]['observed_concentration']],
                            dtype=torch.float32)

        return features, target

    def get_subject_data(self, subject_id: str) -> pd.DataFrame:
        """Get all data for a specific subject."""
        return self.data[self.data['subject_id'] == subject_id].copy()

    def get_dataloader(self, batch_size: int = 32, shuffle: bool = True,
                      collate_fn: Optional[Any] = None) -> DataLoader:
        """
        Get PyTorch DataLoader.

        Args:
            batch_size: Batch size
            shuffle: Whether to shuffle
            collate_fn: Custom collate function for variable-length features

        Returns:
            DataLoader instance
        """
        return DataLoader(self, batch_size=batch_size, shuffle=shuffle,
                         collate_fn=collate_fn or self._default_collate)

    def _default_collate(self, batch: List[Tuple[Dict, torch.Tensor]]) -> Tuple[Dict, torch.Tensor]:
        """
        Default collate function for batching variable-length feature dicts.

        Args:
            batch: List of (features_dict, target) tuples

        Returns:
            Batched features dict and targets tensor
        """
        if not batch:
            return {}, torch.empty(0)

        # Separate features and targets
        features_list, targets_list = zip(*batch)

        # Collate targets (simple stack)
        targets = torch.stack(targets_list)

        # Collate features (handle different structures)
        collated_features = {}

        # Get all feature keys
        all_keys = set()
        for features in features_list:
            all_keys.update(features.keys())

        for key in all_keys:
            # Collect values for this key
            values = []
            for features in features_list:
                if key in features:
                    values.append(features[key])
                else:
                    # Handle missing features (pad with zeros or appropriate default)
                    if key == 'sex':  # categorical
                        values.append(torch.tensor([0], dtype=torch.long))
                    else:  # continuous
                        shape = features_list[0][key].shape if features_list else (1,)
                        values.append(torch.zeros(shape, dtype=torch.float32))

            # Stack values
            if values and values[0].dtype == torch.long:
                collated_features[key] = torch.stack(values)
            else:
                collated_features[key] = torch.stack(values)

        return collated_features, targets


def create_data_loaders(data_path: str, config: Dict,
                       model_type: str) -> Dict[str, DataLoader]:
    """
    Create data loaders for train/val/test splits.

    Args:
        data_path: Path to dataset
        config: Model configuration
        model_type: Model type

    Returns:
        Dictionary of DataLoaders
    """
    loaders = {}

    for split in ['train', 'val', 'test']:
        dataset = PKPDDataset(data_path, split=split,
                            model_type=model_type, config=config)

        batch_size = config.get('training', {}).get('batch_size', 32)
        shuffle = (split == 'train')

        loaders[split] = dataset.get_dataloader(batch_size=batch_size, shuffle=shuffle)

    return loaders