"""
main.py

End-to-end pipeline:
  DICOM folder -> NIfTI -> TotalSegmentator -> color-mapped overlay PNGs -> Dose Estimation

Usage:
    python main.py --dicom-dir ./data/exported_series --out ./outputs/run1 --fast
    python main.py --dicom-dir ./data/exported_series --out ./outputs/run1 --fast --with-dose --model-dir ../models

Add --fast for a quicker, lower-resolution segmentation pass (3mm model
instead of 1.5mm) -- recommended for annotation/overlay use since it's
visually near-identical but much faster.

Add --with-dose to enable AI dose estimation using your trained ensemble models.
"""
import os
import sys
import argparse
import json

from src.dicom_io import load_dicom_series, dicom_folder_to_nifti
from src.segment import (
    run_totalsegmentator, load_masks, merge_masks,
    derive_air_mask, derive_body_mask, get_bone_classes,
)
from src.label_mapping import AUTO_LABEL_MAP, MANUAL_ONLY_ORGANS
from src.annotate import save_annotated_series


def calculate_doses_with_ensemble(organ_masks, volume_hu, dicom_slices, model_dir):
    """
    Calculate organ doses using your trained ensemble models.

    Args:
        organ_masks: Dict of organ name -> boolean mask
        volume_hu: CT volume in Hounsfield Units
        dicom_slices: List of DICOM slice objects
        model_dir: Path to your trained models directory

    Returns:
        Dict with dose estimation results
    """
    print("\n[DOSE ESTIMATION] Loading AI models...")

    # Import your ensemble model
    sys.path.insert(0, os.path.dirname(model_dir))
    try:
        from models.ensemble_dose_predictor import EnsembleDosePredictor
    except ImportError:
        print("[ERROR] Could not import ensemble_dose_predictor from models/")
        print(f"       Make sure {model_dir} contains ensemble_dose_predictor.py")
        return None

    # Load trained model
    try:
        predictor = EnsembleDosePredictor.load(model_dir, device='cpu')
        print(f"[OK] Loaded ensemble model from {model_dir}")
    except Exception as e:
        print(f"[ERROR] Could not load model: {e}")
        return None

    # Extract scan parameters from DICOM
    first_slice = dicom_slices[0]
    kvp = float(getattr(first_slice, 'KVP', 120.0))

    # Try to get CTDIvol from DICOM metadata
    ctdivol_mgy = 10.0  # Default fallback
    if hasattr(first_slice, 'CTDIvol'):
        ctdivol_mgy = float(first_slice.CTDIvol)
    elif hasattr(first_slice, 'Exposure'):
        # Rough estimation if CTDIvol not available
        exposure = float(first_slice.Exposure)
        ctdivol_mgy = exposure * 0.01

    num_slices = len(dicom_slices)
    slice_thickness = float(getattr(first_slice, 'SliceThickness', 5.0))

    print(f"[SCAN] kVp: {kvp:.0f}, CTDIvol: {ctdivol_mgy:.2f} mGy, Slices: {num_slices}")

    # Calculate organ features and prepare for AI prediction
    import pandas as pd
    import numpy as np

    feature_list = []
    organ_names = []

    for organ_name, mask in organ_masks.items():
        if mask is None or not mask.any():
            continue

        # Calculate volume
        voxel_spacing = [slice_thickness, 1.0, 1.0]  # Assuming 1mm in-plane
        voxel_volume_mm3 = np.prod(voxel_spacing)
        volume_cm3 = np.sum(mask) * voxel_volume_mm3 / 1000.0

        # Calculate HU statistics
        organ_hu = volume_hu[mask]
        mean_hu = float(np.mean(organ_hu))
        median_hu = float(np.median(organ_hu))
        std_hu = float(np.std(organ_hu))

        # Calculate distance from isocenter (simplified)
        z_coords = np.where(mask.any(axis=(1, 2)))[0]
        if len(z_coords) == 0:
            continue
        z_center = (z_coords.min() + z_coords.max()) / 2.0
        distance_from_isocenter_mm = abs(z_center - num_slices / 2.0) * slice_thickness

        # Calculate compactness
        surface_area = np.sum(mask[:-1,:,:] != mask[1:,:,:]) + \
                      np.sum(mask[:,:-1,:] != mask[:,1:,:]) + \
                      np.sum(mask[:,:,:-1] != mask[:,:,1:])
        volume_voxels = np.sum(mask)
        compactness = (36 * np.pi * volume_voxels**2) / (surface_area**3) if surface_area > 0 else 0.0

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
        print("[WARNING] No organs detected for dose calculation")
        return None

    # Predict doses
    print(f"\n[AI] Predicting doses for {len(feature_list)} organs...")
    df = pd.DataFrame(feature_list)

    try:
        predictions = predictor.predict(df)

        # Organize results
        organ_doses = {}
        total_effective_dose = 0.0

        # ICRP tissue weighting factors
        tissue_weights = {
            'LIVER': 0.04, 'SPLEEN': 0.04, 'KIDNEYS': 0.015, 'STOMACH': 0.12,
            'PANCREAS': 0.04, 'GALL BLADDER': 0.04, 'HEART': 0.04,
            'LUNGS': 0.12, 'BONES': 0.12, 'MUSCLE': 0.04, 'BOWEL': 0.12,
            'URINARY BLADDER': 0.04, 'PROSTATE': 0.08, 'UTERUS': 0.08,
            'VESSELS': 0.04, 'SPINAL CORD': 0.04, 'FAT': 0.04, 'AIR': 0.0
        }

        for i, organ_name in enumerate(organ_names):
            absorbed_dose_mgy = float(predictions[i])
            tissue_weight = tissue_weights.get(organ_name, 0.04)
            effective_dose_msv = absorbed_dose_mgy * tissue_weight

            organ_doses[organ_name] = {
                'absorbed_dose_mgy': absorbed_dose_mgy,
                'effective_dose_msv': effective_dose_msv,
                'tissue_weight': tissue_weight,
                'volume_cm3': feature_list[i]['volume_cm3'],
                'mean_hu': feature_list[i]['mean_hu']
            }

            total_effective_dose += effective_dose_msv

        # Sort by dose
        organ_doses = dict(sorted(organ_doses.items(),
                                 key=lambda x: x[1]['absorbed_dose_mgy'],
                                 reverse=True))

        # Calculate risk category
        if total_effective_dose < 1.0:
            risk_category = "Minimal Risk"
        elif total_effective_dose < 10.0:
            risk_category = "Low Risk"
        elif total_effective_dose < 50.0:
            risk_category = "Moderate Risk"
        else:
            risk_category = "Elevated Risk"

        # Background radiation equivalent
        annual_background_msv = 3.0
        equivalent_months = (total_effective_dose / annual_background_msv) * 12

        dose_summary = {
            'total_effective_dose_msv': total_effective_dose,
            'total_ctdivol_mgy': ctdivol_mgy,
            'risk_category': risk_category,
            'equivalent_background_months': equivalent_months,
            'scan_parameters': {
                'kvp': kvp,
                'ctdivol_mgy': ctdivol_mgy,
                'num_slices': num_slices,
                'slice_thickness_mm': slice_thickness
            },
            'organ_doses': organ_doses
        }

        print(f"\n{'='*70}")
        print("DOSE ESTIMATION RESULTS")
        print(f"{'='*70}")
        print(f"Total Effective Dose: {total_effective_dose:.2f} mSv")
        print(f"Risk Category: {risk_category}")
        print(f"Equivalent to {equivalent_months:.1f} months of natural background radiation")
        print(f"\nTop 5 Organ Doses:")
        for i, (organ, dose_info) in enumerate(list(organ_doses.items())[:5]):
            print(f"  {i+1}. {organ}: {dose_info['absorbed_dose_mgy']:.2f} mGy")
        print(f"{'='*70}\n")

        return dose_summary

    except Exception as e:
        print(f"[ERROR] Dose prediction failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    parser = argparse.ArgumentParser(description="Annotate an abdomen DICOM series with the Mereena color scheme + AI Dose Estimation")
    parser.add_argument("--dicom-dir", required=True, help="Folder of exported DICOM (.dcm) files")
    parser.add_argument("--out", default="./outputs/run", help="Output folder")
    parser.add_argument("--fast", action="store_true", help="Use TotalSegmentator's faster/lower-res (3mm) model")
    parser.add_argument("--fastest", action="store_true", help="Even lower-res pass, good for a quick test run only")
    parser.add_argument("--device", default="gpu", choices=["gpu", "cpu", "mps"],
                         help="gpu (default, auto CUDA), mps (Apple Silicon), or cpu")
    parser.add_argument("--all-classes", action="store_true",
                         help="Predict all ~117 TotalSegmentator structures instead of just the "
                              "organs this project needs. Much slower -- only use if you want "
                              "the full raw output for something else.")
    parser.add_argument("--level", type=int, default=40, help="CT window level (HU)")
    parser.add_argument("--width", type=int, default=400, help="CT window width (HU)")
    parser.add_argument("--alpha", type=float, default=0.45, help="Overlay opacity 0-1")
    parser.add_argument("--no-legend", action="store_true", help="Don't draw the color-key panel")
    parser.add_argument("--no-fat", action="store_true",
                         help="Skip the extra tissue_types model run for FAT (faster, no FAT color)")

    # NEW: Dose estimation arguments
    parser.add_argument("--with-dose", action="store_true",
                         help="Enable AI dose estimation with your trained ensemble models")
    parser.add_argument("--model-dir", default="/c/Users/omkar/OneDrive/Desktop/abdomen_organ_annotator/trained_models",
                         help="Path to trained dose estimation models directory")

    args = parser.parse_args()

    nifti_path = os.path.join(args.out, "volume.nii.gz")
    seg_dir = os.path.join(args.out, "segmentation_masks")
    fat_dir = os.path.join(args.out, "segmentation_masks_fat")
    slices_dir = os.path.join(args.out, "annotated_slices")

    print("Step 1/5: Loading DICOM series...")
    volume_hu, dicom_slices = load_dicom_series(args.dicom_dir)
    dicom_folder_to_nifti(args.dicom_dir, nifti_path)

    # Overwrite the static fallback BONES list with whatever bone classes
    # your installed TotalSegmentator version actually ships -- this fixes
    # incomplete/incorrect bone output caused by a hand-typed partial list.
    AUTO_LABEL_MAP["BONES"] = get_bone_classes(task="total")

    all_ts_classes = sorted({c for classes in AUTO_LABEL_MAP.values() if classes for c in classes})

    print("Step 2/5: Running TotalSegmentator 'total' task (organs + bones)...")
    run_totalsegmentator(
        nifti_path, seg_dir,
        fast=args.fast,
        fastest=args.fastest,
        device=args.device,
        body_seg=True,
        roi_subset=None if args.all_classes else all_ts_classes,
        task="total",
    )

    print("Step 3/5: Mapping segmentation output to your color legend...")
    raw_masks = load_masks(seg_dir, all_ts_classes)

    organ_masks = {}
    for organ, ts_classes in AUTO_LABEL_MAP.items():
        if ts_classes is None:
            continue  # handled separately (AIR)
        merged = merge_masks(raw_masks, ts_classes)
        if merged is not None:
            organ_masks[organ] = merged

    # AIR: derived from HU, restricted to a REAL filled body mask
    body_mask = derive_body_mask(volume_hu, hu_threshold=-500)
    organ_masks["AIR"] = derive_air_mask(volume_hu, body_mask=body_mask)

    # FAT: TotalSegmentator's "total" task has no fat class
    if not args.no_fat:
        print("Step 4/5: Running TotalSegmentator 'tissue_types' task (FAT)...")
        run_totalsegmentator(
            nifti_path, fat_dir,
            fast=args.fast,
            fastest=args.fastest,
            device=args.device,
            body_seg=True,
            roi_subset=["subcutaneous_fat", "torso_fat"],
            task="tissue_types",
        )
        fat_masks = load_masks(fat_dir, ["subcutaneous_fat", "torso_fat"])
        organ_masks["FAT"] = merge_masks(fat_masks, ["subcutaneous_fat", "torso_fat"])
    else:
        print("Step 4/5: Skipping FAT (--no-fat)")

    print("Step 5/5: Rendering annotated slices...")
    save_annotated_series(volume_hu, organ_masks, slices_dir,
                           level=args.level, width=args.width,
                           alpha=args.alpha, with_legend=not args.no_legend)

    # NEW: AI Dose Estimation
    if args.with_dose:
        print("\n" + "="*70)
        print("STEP 6: AI DOSE ESTIMATION")
        print("="*70)

        dose_results = calculate_doses_with_ensemble(
            organ_masks, volume_hu, dicom_slices, args.model_dir
        )

        if dose_results:
            # Save dose results
            dose_report_path = os.path.join(args.out, "dose_report.json")
            with open(dose_report_path, 'w') as f:
                json.dump(dose_results, f, indent=2)
            print(f"\n[SAVED] Dose report: {dose_report_path}")

            # Save CSV summary
            import pandas as pd
            dose_df = pd.DataFrame([
                {
                    'organ': organ,
                    'volume_cm3': info['volume_cm3'],
                    'mean_hu': info['mean_hu'],
                    'absorbed_dose_mgy': info['absorbed_dose_mgy'],
                    'effective_dose_msv': info['effective_dose_msv'],
                    'tissue_weight': info['tissue_weight']
                }
                for organ, info in dose_results['organ_doses'].items()
            ])
            csv_path = os.path.join(args.out, "organ_doses.csv")
            dose_df.to_csv(csv_path, index=False)
            print(f"[SAVED] Dose CSV: {csv_path}")

    print("\nDone.")
    print(f"Annotated slices: {slices_dir}")
    if args.with_dose and dose_results:
        print(f"Dose estimation: {args.out}/dose_report.json")

    print("\nNOTE: the following organs from your legend have NO public pretrained")
    print("model and were NOT colored automatically (see README):")
    for o in MANUAL_ONLY_ORGANS:
        print(f"  - {o}")


if __name__ == "__main__":
    main()
