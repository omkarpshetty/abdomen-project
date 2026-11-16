# Complete Guide: Running CT Abdomen Organ Annotator with AI Dose Estimation in VS Code

## Prerequisites

1. **Python 3.10+** installed
2. **VS Code** installed
3. **Git** (if cloning from repository)

## Step-by-Step Setup

### 1. Open Project in VS Code

```bash
# Navigate to project folder
cd C:\Users\omkar\OneDrive\Desktop\abdomen_organ_annotator

# Open in VS Code
code .
```

### 2. Create Virtual Environment

Open VS Code Terminal (Ctrl + ` or View → Terminal):

```bash
# Create virtual environment
python -m venv venv

# Activate it
# Windows (Command Prompt):
venv\Scripts\activate

# Windows (PowerShell):
venv\Scripts\Activate.ps1

# Windows (Git Bash):
source venv/Scripts/activate

# Mac/Linux:
source venv/bin/activate
```

You should see `(venv)` in your terminal prompt.

### 3. Install Dependencies

```bash
# Install all backend dependencies
pip install -r requirements.txt

# Install frontend server dependencies
pip install -r requirements_frontend.txt

# Verify installation
pip list
```

Expected key packages:
- `torch` (PyTorch)
- `totalsegmentator`
- `flask`
- `flask-cors`
- `numpy`
- `pydicom`
- `scikit-learn`
- `xgboost`

### 4. Download TotalSegmentator Models (First Time Only)

The models will download automatically on first run, but you can pre-download:

```bash
python -c "from totalsegmentator.python_api import totalsegmentator; print('TotalSegmentator ready')"
```

This downloads ~2GB of model weights (one-time only).

## Running the Application

### Option 1: Integrated Web Interface (Recommended)

```bash
python server.py
```

**Output:**
```
======================================================================
CT ABDOMEN ORGAN ANNOTATOR WITH AI DOSE ESTIMATION
======================================================================

Starting server...
Open your browser and go to: http://localhost:5000

Press Ctrl+C to stop
======================================================================
```

**Then:**
1. Open browser to `http://localhost:5000`
2. Click "Choose DICOM Folder"
3. Select folder containing `.dcm` files
4. Click "Process & Analyze"
5. Wait for results (progress bar shows status)
6. View annotated images and dose estimates

### Option 2: Command Line (Backend Only)

For standalone processing without web interface:

```bash
python ai_dose_system.py --dicom-dir ./data/sample_patient --output ./results/
```

**Options:**
- `--dicom-dir` : Path to folder with DICOM files (required)
- `--output` : Output directory (default: ./outputs/)
- `--fast` : Use faster model (recommended)
- `--device` : gpu, cpu, or mps (Apple Silicon)

## What Each File Does

### Core Backend Files
- **`ai_dose_system.py`** - Main AI dose estimation pipeline
- **`server.py`** - Flask web server (API + frontend)
- **`main.py`** - Standalone organ annotation script
- **`color_map.py`** - Organ color definitions

### Frontend Files
- **`frontend/public/index.html`** - Web UI interface
- **`frontend/public/app.js`** - Frontend JavaScript logic

### Source Modules (`src/`)
- **`organ_segmenter.py`** - TotalSegmentator wrapper
- **`patient_dose_calculator.py`** - Dose calculations
- **`database_connector.py`** - Optional database storage

### Model Files (`models/`)
- **`ensemble_dose_predictor.py`** - AI ensemble model (RF + XGBoost)

### Trained Models (`trained_models/`)
- Pre-trained ensemble models for dose prediction

## Troubleshooting

### "ModuleNotFoundError: No module named 'flask'"
```bash
pip install flask flask-cors
```

### "ModuleNotFoundError: No module named 'totalsegmentator'"
```bash
pip install totalsegmentator
```

### "No GPU detected" or CUDA errors
```bash
# Use CPU mode instead:
python server.py --device cpu
```

Or edit `server.py` and change the command in `run_processing()`:
```python
cmd = [
    'python', 'ai_dose_system.py',
    '--dicom-dir', job['dicom_dir'],
    '--output', output_dir,
    '--fast',
    '--device', 'cpu'  # Add this line
]
```

### Port 5000 already in use
Edit `server.py` and change the port:
```python
app.run(host='0.0.0.0', port=8080, debug=True, threaded=True)
```

### Browser can't select folder
- Use Chrome, Firefox, or Edge (Safari has limited folder support)
- Make sure you select a folder, not individual files
- The folder must contain `.dcm` files

### Images not displaying
- Check that processing completed successfully
- Look for errors in terminal
- Verify annotated images exist in output folder

## Expected Output

### Web Interface Shows:
1. **Annotated CT Slices**
   - Colored organ overlays
   - Navigation controls (Previous/Next)
   - Slice counter (e.g., "Slice 25 / 100")
   - Organ legend with colors

2. **AI Dose Estimation Results**
   - **Total Effective Dose** (mSv)
   - **CTDIvol** (mGy)
   - **Risk Category** (Low/Moderate/High)
   - **Background Equivalent** (months of natural radiation)
   - **Organ-Specific Doses Table**
     - Organ name
     - Volume (cm³)
     - Absorbed dose (mGy)
     - Effective dose (mSv)

### File Outputs:
```
output/
├── annotated_slices/
│   ├── annotated_0000.png
│   ├── annotated_0001.png
│   └── ...
├── segmentation_masks/
│   ├── liver.nii.gz
│   ├── kidney_left.nii.gz
│   └── ...
├── dose_report.json
└── volume.nii.gz
```

## Performance Notes

- **First run**: 5-15 minutes (downloads models + processing)
- **Subsequent runs**: 2-5 minutes with `--fast` flag
- **GPU vs CPU**: GPU is 10-20x faster
- **Memory usage**: 4-8 GB RAM typical

## VS Code Tips

### Create a Launch Configuration

Create `.vscode/launch.json`:

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "Run Web Server",
            "type": "python",
            "request": "launch",
            "program": "${workspaceFolder}/server.py",
            "console": "integratedTerminal",
            "justMyCode": true
        },
        {
            "name": "Run AI Dose System",
            "type": "python",
            "request": "launch",
            "program": "${workspaceFolder}/ai_dose_system.py",
            "args": [
                "--dicom-dir", "./data/sample_patient",
                "--output", "./results/",
                "--fast"
            ],
            "console": "integratedTerminal",
            "justMyCode": true
        }
    ]
}
```

Then press **F5** to run with debugging.

### Recommended Extensions

- Python (Microsoft)
- Pylance
- autoDocstring
- Better Comments

## Support

For issues or questions, check:
1. This README file
2. `README_FRONTEND.md` for frontend-specific details
3. `README.md` for organ annotation details
4. Project documentation files in the root directory

## Important Notes

✅ The frontend is now **properly integrated** with dose estimation  
✅ Images are **correctly sized** (max-width: 600px)  
✅ **Duplicate files removed** from worktrees  
✅ **Single unified system** with web interface  

The system uses:
- **TotalSegmentator** for organ segmentation
- **Ensemble AI model** (Random Forest + XGBoost) for dose prediction
- **ICRP tissue weighting factors** for effective dose calculation
