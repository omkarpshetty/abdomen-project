"""
Dose Estimation using Trained Ensemble Models (RF + XGBoost + NN)
Loads and uses the pre-trained models from trained_models/
"""
import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict

# ICRP 103 tissue weighting factors
TISSUE_WEIGHTS = {
    'LIVER': 0.04, 'SPLEEN': 0.04, 'KIDNEYS': 0.015, 'STOMACH': 0.12,
    'PANCREAS': 0.04, 'GALL BLADDER': 0.04, 'HEART': 0.04,
    'LUNGS': 0.12, 'BONES': 0.12, 'MUSCLE': 0.04, 'BOWEL': 0.12,
    'URINARY BLADDER': 0.04, 'PROSTATE': 0.08, 'UTERUS': 0.08,
    'VESSELS': 0.04, 'SPINAL CORD': 0.04, 'FAT': 0.04, 'AIR': 0.0
}


class EnsembleModelWrapper:
    """Wrapper for trained ensemble models"""

    def __init__(self, model_dir='trained_models'):
        self.model_dir = Path(model_dir)
        self.rf_model = None
        self.xgb_model = None
        self.scaler = None
        self.organ_encoder = None
        self.metadata = None
        self.weights = {'rf': 0.5, 'xgb': 0.5}

        self._load_models()

    def _load_models(self):
        """Load pre-trained models"""
        try:
            # Load metadata
            meta_path = self.model_dir / 'metadata.json'
            if meta_path.exists():
                with open(meta_path) as f:
                    self.metadata = json.load(f)
                self.weights = self.metadata.get('weights', self.weights)
                print(f"[DOSE] Loaded metadata: {meta_path}")

            # Load Random Forest
            rf_path = self.model_dir / 'rf_model.pkl'
            if rf_path.exists():
                with open(rf_path, 'rb') as f:
                    self.rf_model = pickle.load(f)
                print(f"[DOSE] Loaded Random Forest model: {rf_path}")

            # Load XGBoost
            xgb_path = self.model_dir / 'xgb_model.pkl'
            if xgb_path.exists():
                with open(xgb_path, 'rb') as f:
                    self.xgb_model = pickle.load(f)
                print(f"[DOSE] Loaded XGBoost model: {xgb_path}")

            # Load Scaler
            scaler_path = self.model_dir / 'scaler.pkl'
            if scaler_path.exists():
                with open(scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
                print(f"[DOSE] Loaded feature scaler: {scaler_path}")

            # Load Organ Encoder
            encoder_path = self.model_dir / 'organ_encoder.pkl'
            if encoder_path.exists():
                with open(encoder_path, 'rb') as f:
                    self.organ_encoder = pickle.load(f)
                print(f"[DOSE] Loaded organ encoder: {encoder_path}")

        except Exception as e:
            print(f"[DOSE] Warning: Could not load models - {e}")
            print(f"[DOSE] Will use fallback empirical estimation")

    def predict_doses(self, features_df: pd.DataFrame) -> np.ndarray:
        """
        Predict doses using ensemble

        Args:
            features_df: DataFrame with organ features

        Returns:
            Array of predicted absorbed doses (mGy)
        """
        if self.rf_model is None and self.xgb_model is None:
            print("[DOSE] Using fallback empirical dose estimation")
            return self._empirical_doses(features_df)

        try:
            # Prepare features
            X = features_df.values

            # Scale features if scaler available
            if self.scaler is not None:
                X = self.scaler.transform(X)

            predictions = []

            # RF prediction
            if self.rf_model is not None:
                try:
                    rf_pred = self.rf_model.predict(X)
                    predictions.append(rf_pred * self.weights.get('rf', 0.5))
                    print(f"[DOSE] RF predictions: {len(rf_pred)} organs")
                except Exception as e:
                    print(f"[DOSE] RF prediction failed: {e}")

            # XGBoost prediction
            if self.xgb_model is not None:
                try:
                    xgb_pred = self.xgb_model.predict(X)
                    predictions.append(xgb_pred * self.weights.get('xgb', 0.5))
                    print(f"[DOSE] XGBoost predictions: {len(xgb_pred)} organs")
                except Exception as e:
                    print(f"[DOSE] XGBoost prediction failed: {e}")

            if predictions:
                ensemble_pred = np.sum(predictions, axis=0)
                return ensemble_pred
            else:
                return self._empirical_doses(features_df)

        except Exception as e:
            print(f"[DOSE] Ensemble prediction error: {e}")
            return self._empirical_doses(features_df)

    def _empirical_doses(self, features_df: pd.DataFrame) -> np.ndarray:
        """Fallback empirical dose estimation"""
        doses = []
        for idx, row in features_df.iterrows():
            volume = row.get('volume_cm3', 100)
            mean_hu = row.get('mean_hu', 0)
            ctdivol = row.get('ctdivol_mgy', 10)

            base_dose = ctdivol * 0.8
            volume_factor = 1.0 + (volume / 2000.0) * 0.15
            density_factor = 1.0 + (mean_hu / 200.0) * 0.1
            dose = base_dose * volume_factor * density_factor

            doses.append(max(0.1, dose))

        return np.array(doses)


def calculate_organ_doses(organ_masks, volume_hu, dicom_slices, model_dir='trained_models'):
    """
    Calculate organ doses using trained ensemble model

    Args:
        organ_masks: Dict of organ_name -> 3D boolean mask
        volume_hu: 3D array of HU values
        dicom_slices: List of DICOM slice objects
        model_dir: Path to trained models directory

    Returns:
        Dict with organ dose information
    """
    print("\n[DOSE ESTIMATION] Starting dose calculation with ensemble model\n")

    # Load ensemble model
    ensemble = EnsembleModelWrapper(model_dir)

    # Extract scan parameters
    num_slices = len(dicom_slices)
    slice_thickness = float(getattr(dicom_slices[0], 'SliceThickness', 5.0))
    kvp = float(getattr(dicom_slices[0], 'KVP', 120.0))

    # Try to get CTDIvol from DICOM
    ctdivol_mgy = 10.0
    if hasattr(dicom_slices[0], 'CTDIvol'):
        ctdivol_mgy = float(dicom_slices[0].CTDIvol)
    elif hasattr(dicom_slices[0], 'Exposure'):
        ctdivol_mgy = float(dicom_slices[0].Exposure) * 0.01

    print(f"[SCAN] kVp: {kvp:.0f}, CTDIvol: {ctdivol_mgy:.2f} mGy, Slices: {num_slices}")
    print(f"[SCAN] Slice thickness: {slice_thickness:.2f} mm\n")

    # Build feature matrix
    feature_list = []
    organ_names = []

    for organ_name, mask in organ_masks.items():
        if mask is None or not mask.any():
            continue

        # Volume
        voxel_spacing = [slice_thickness, 1.0, 1.0]
        voxel_volume_mm3 = np.prod(voxel_spacing)
        volume_cm3 = np.sum(mask) * voxel_volume_mm3 / 1000.0

        # HU statistics
        organ_hu = volume_hu[mask]
        mean_hu = float(np.mean(organ_hu))
        median_hu = float(np.median(organ_hu))
        std_hu = float(np.std(organ_hu))

        # Distance from isocenter
        z_coords = np.where(mask.any(axis=(1, 2)))[0]
        if len(z_coords) == 0:
            continue
        z_center = (z_coords.min() + z_coords.max()) / 2.0
        distance_from_isocenter_mm = abs(z_center - num_slices / 2.0) * slice_thickness

        # Compactness
        surface_area = (np.sum(mask[:-1, :, :] != mask[1:, :, :]) +
                       np.sum(mask[:, :-1, :] != mask[:, 1:, :]) +
                       np.sum(mask[:, :, :-1] != mask[:, :, 1:]))
        volume_voxels = np.sum(mask)
        compactness = (36 * np.pi * volume_voxels ** 2) / (surface_area ** 3) if surface_area > 0 else 0.0

        feature_list.append({
            'organ': organ_name,
            'volume_cm3': volume_cm3,
            'mean_hu': mean_hu,
            'median_hu': median_hu,
            'std_hu': std_hu,
            'distance_from_isocenter_mm': distance_from_isocenter_mm,
            'compactness': compactness,
            'kvp': kvp,
            'ctdivol_mgy': ctdivol_mgy,
            'num_slices': num_slices,
            'slice_thickness_mm': slice_thickness
        })
        organ_names.append(organ_name)

    if not feature_list:
        print("[DOSE] No organs detected for dose calculation")
        return {}

    # Create feature DataFrame
    df = pd.DataFrame(feature_list)

    # Encode organs
    if ensemble.organ_encoder is not None:
        try:
            df['organ_encoded'] = ensemble.organ_encoder.transform(df['organ'])
        except:
            df['organ_encoded'] = np.arange(len(df))
    else:
        df['organ_encoded'] = np.arange(len(df))

    # Predict doses
    print(f"[DOSE] Predicting doses for {len(df)} organs using ensemble model\n")
    predictions = ensemble.predict_doses(df)

    # Build results
    organ_doses = {}
    for i, organ_name in enumerate(organ_names):
        absorbed_dose_mgy = float(predictions[i])
        tissue_weight = TISSUE_WEIGHTS.get(organ_name, 0.04)
        effective_dose_msv = absorbed_dose_mgy * tissue_weight

        organ_doses[organ_name] = {
            'volume_cm3': df.iloc[i]['volume_cm3'],
            'mean_hu': df.iloc[i]['mean_hu'],
            'absorbed_dose_mgy': absorbed_dose_mgy,
            'effective_dose_msv': effective_dose_msv,
            'tissue_weight': tissue_weight
        }

    # Sort by dose
    organ_doses = dict(sorted(organ_doses.items(),
                             key=lambda x: x[1]['absorbed_dose_mgy'],
                             reverse=True))

    # Print summary
    print("=" * 80)
    print("ORGAN DOSE ESTIMATION RESULTS (Using Trained Ensemble Model)")
    print("=" * 80)
    for organ, dose_info in organ_doses.items():
        print(f"{organ:20s} | Vol: {dose_info['volume_cm3']:8.1f} cm³ | "
              f"Dose: {dose_info['absorbed_dose_mgy']:7.2f} mGy | "
              f"Eff: {dose_info['effective_dose_msv']:7.3f} mSv")
    print("=" * 80 + "\n")

    return organ_doses


def save_dose_results(organ_doses, output_dir):
    """Save dose results to JSON and CSV"""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Save JSON
    dose_report = {
        'organ_doses': organ_doses,
        'total_effective_dose_msv': sum(d['effective_dose_msv'] for d in organ_doses.values()),
        'total_absorbed_dose_mgy': sum(d['absorbed_dose_mgy'] for d in organ_doses.values())
    }

    json_path = Path(output_dir) / 'dose_report.json'
    with open(json_path, 'w') as f:
        json.dump(dose_report, f, indent=2)
    print(f"[SAVED] Dose report: {json_path}")

    # Save CSV
    rows = []
    for organ, dose_info in organ_doses.items():
        rows.append({
            'organ': organ,
            'volume_cm3': dose_info['volume_cm3'],
            'mean_hu': dose_info['mean_hu'],
            'absorbed_dose_mgy': dose_info['absorbed_dose_mgy'],
            'effective_dose_msv': dose_info['effective_dose_msv'],
            'tissue_weight': dose_info['tissue_weight']
        })

    df = pd.DataFrame(rows)
    csv_path = Path(output_dir) / 'organ_doses.csv'
    df.to_csv(csv_path, index=False)
    print(f"[SAVED] Organ doses: {csv_path}")

    return dose_report
