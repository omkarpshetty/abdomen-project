"""
Simplified AI Dose Estimation - Works with segmentation masks
Calculates organ doses from CT HU values and organ volumes
"""
import numpy as np
import json
from pathlib import Path


class SimpleDoseCalculator:
    """Calculate organ doses from segmentation masks and CT volume"""

    # ICRP 103 tissue weighting factors
    TISSUE_WEIGHTS = {
        'LIVER': 0.04, 'SPLEEN': 0.04, 'KIDNEYS': 0.015, 'STOMACH': 0.12,
        'PANCREAS': 0.04, 'GALL BLADDER': 0.04, 'HEART': 0.04,
        'LUNGS': 0.12, 'BONES': 0.12, 'MUSCLE': 0.04, 'BOWEL': 0.12,
        'URINARY BLADDER': 0.04, 'PROSTATE': 0.08, 'UTERUS': 0.08,
        'VESSELS': 0.04, 'SPINAL CORD': 0.04, 'FAT': 0.04, 'AIR': 0.0
    }

    def __init__(self):
        pass

    def calculate_organ_doses(self, organ_masks, volume_hu, dicom_slices, ctdivol_mgy=10.0):
        """
        Calculate dose for each organ from masks and HU values

        Args:
            organ_masks: Dict of organ_name -> 3D boolean mask
            volume_hu: 3D array of HU values
            dicom_slices: List of DICOM slices (for metadata)
            ctdivol_mgy: CTDIvol from DICOM header

        Returns:
            Dict with organ doses
        """
        organ_doses = {}

        # Get scan parameters
        num_slices = len(dicom_slices)
        slice_thickness = float(getattr(dicom_slices[0], 'SliceThickness', 5.0))
        kvp = float(getattr(dicom_slices[0], 'KVP', 120.0))

        print(f"\n[DOSE CALC] kVp: {kvp:.0f}, CTDIvol: {ctdivol_mgy:.2f} mGy, Slices: {num_slices}\n")

        for organ_name, mask in organ_masks.items():
            if mask is None or not mask.any():
                continue

            # Calculate volume
            voxel_spacing = [slice_thickness, 1.0, 1.0]  # z, y, x in mm
            voxel_volume_mm3 = np.prod(voxel_spacing)
            volume_cm3 = np.sum(mask) * voxel_volume_mm3 / 1000.0

            # Get HU statistics
            organ_hu = volume_hu[mask]
            mean_hu = float(np.mean(organ_hu))

            # Calculate absorbed dose using empirical formula
            # Base: CTDIvol represents average dose across scan length
            base_dose_mgy = ctdivol_mgy * 0.8

            # Adjust for organ properties
            volume_factor = 1.0 + (volume_cm3 / 2000.0) * 0.15  # Larger organs get slightly more dose
            density_factor = 1.0 + (mean_hu / 200.0) * 0.1  # Denser organs absorb more

            absorbed_dose_mgy = base_dose_mgy * volume_factor * density_factor

            # Get tissue weighting factor
            tissue_weight = self.TISSUE_WEIGHTS.get(organ_name, 0.04)

            # Calculate effective dose
            effective_dose_msv = absorbed_dose_mgy * tissue_weight

            organ_doses[organ_name] = {
                'volume_cm3': volume_cm3,
                'mean_hu': mean_hu,
                'absorbed_dose_mgy': absorbed_dose_mgy,
                'effective_dose_msv': effective_dose_msv,
                'tissue_weight': tissue_weight
            }

        # Sort by dose
        organ_doses = dict(sorted(organ_doses.items(),
                                 key=lambda x: x[1]['absorbed_dose_mgy'],
                                 reverse=True))

        # Print results
        print("=" * 70)
        print("ORGAN DOSE ESTIMATION RESULTS")
        print("=" * 70)
        for organ, dose_info in organ_doses.items():
            print(f"{organ:20s} | Vol: {dose_info['volume_cm3']:7.1f} cm³ | "
                  f"Dose: {dose_info['absorbed_dose_mgy']:6.2f} mGy | "
                  f"Eff: {dose_info['effective_dose_msv']:6.3f} mSv")
        print("=" * 70 + "\n")

        return organ_doses

    def save_dose_results(self, organ_doses, output_dir):
        """Save dose results to JSON and CSV"""
        import pandas as pd

        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Save as JSON
        dose_report = {
            'organ_doses': organ_doses,
            'total_effective_dose_msv': sum(d['effective_dose_msv'] for d in organ_doses.values()),
            'total_absorbed_dose_mgy': sum(d['absorbed_dose_mgy'] for d in organ_doses.values())
        }

        json_path = Path(output_dir) / 'dose_report.json'
        with open(json_path, 'w') as f:
            json.dump(dose_report, f, indent=2)
        print(f"[SAVED] {json_path}")

        # Save as CSV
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
        print(f"[SAVED] {csv_path}")

        return dose_report
