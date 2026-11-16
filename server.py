"""
Flask backend server for CT Abdomen Organ Annotator with AI Dose Estimation

Provides REST API endpoints for:
- File upload
- Processing (segmentation + dose estimation)
- Results retrieval
- Image serving
"""
from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS
import os
import tempfile
import shutil
import subprocess
import json
from pathlib import Path
import uuid
import threading

app = Flask(__name__, static_folder='frontend/public')
CORS(app)

# Store processing jobs
jobs = {}

@app.route('/')
def index():
    return send_file('frontend/public/index.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory('frontend/public', path)

@app.route('/api/upload', methods=['POST'])
def upload():
    """Upload DICOM files"""
    if 'files' not in request.files:
        return jsonify({'error': 'No files provided'}), 400

    files = request.files.getlist('files')
    if not files:
        return jsonify({'error': 'No files uploaded'}), 400

    # Create job
    job_id = str(uuid.uuid4())[:8]
    temp_dir = tempfile.mkdtemp(prefix=f'ct_dose_{job_id}_')
    dicom_dir = os.path.join(temp_dir, 'dicoms')
    os.makedirs(dicom_dir, exist_ok=True)

    # Save files - handle nested folder structures
    saved_count = 0
    for file in files:
        if file.filename and file.filename.endswith('.dcm'):
            # Get just the base filename, ignore folder structure
            base_filename = os.path.basename(file.filename)
            # Create safe filename
            safe_filename = base_filename.replace('/', '_').replace('\\', '_')
            filepath = os.path.join(dicom_dir, safe_filename)
            file.save(filepath)
            saved_count += 1

    if saved_count == 0:
        return jsonify({'error': 'No valid DICOM files found'}), 400

    jobs[job_id] = {
        'status': 'uploaded',
        'progress': 10,
        'message': 'Files uploaded successfully',
        'temp_dir': temp_dir,
        'dicom_dir': dicom_dir
    }

    return jsonify({'job_id': job_id, 'files_uploaded': saved_count})

@app.route('/api/process/<job_id>', methods=['POST'])
def process(job_id):
    """Start processing"""
    if job_id not in jobs:
        return jsonify({'error': 'Job not found'}), 404

    job = jobs[job_id]
    data = request.get_json() or {}
    with_dose = data.get('with_dose', True)

    job['status'] = 'processing'
    job['progress'] = 20
    job['message'] = 'Starting organ segmentation and AI dose estimation...'

    # Run processing in background
    thread = threading.Thread(target=run_processing, args=(job_id, with_dose))
    thread.daemon = True
    thread.start()

    return jsonify({'status': 'started'})

def run_processing(job_id, with_dose):
    """Run the main.py processing with dose estimation"""
    job = jobs[job_id]
    output_dir = os.path.join(job['temp_dir'], 'output')
    job['logs'] = ''

    try:
        # Update status
        job['progress'] = 30
        job['message'] = 'Running TotalSegmentator and AI dose prediction...'

        # Build command
        cmd = [
            'python', 'main.py',
            '--dicom-dir', job['dicom_dir'],
            '--out', output_dir,
            '--fast',
            '--device', 'cpu'
        ]

        if with_dose:
            cmd.append('--with-dose')
            cmd.extend(['--model-dir', 'trained_models'])

        # Run
        result = subprocess.run(cmd, capture_output=True, text=True)

        # Capture output
        output_text = result.stdout + '\n' + result.stderr
        job['logs'] = output_text

        if result.returncode != 0:
            job['status'] = 'failed'
            job['message'] = f'Processing failed'
            return

        job['progress'] = 100
        job['status'] = 'completed'
        job['message'] = 'Processing complete'
        job['output_dir'] = output_dir

        # Load results
        load_job_results(job_id)

    except Exception as e:
        job['status'] = 'failed'
        job['message'] = str(e)
        job['logs'] = str(e)

def load_job_results(job_id):
    """Load results from output directory"""
    job = jobs[job_id]
    output_dir = job['output_dir']

    # Load dose report if exists (JSON format from main.py --with-dose)
    dose_report_path = os.path.join(output_dir, 'dose_report.json')
    dose_summary = None

    if os.path.exists(dose_report_path):
        try:
            with open(dose_report_path) as f:
                dose_summary = json.load(f)
        except:
            pass

    # If no dose_report.json, try parsing dose results from CSV
    if not dose_summary:
        organ_doses_csv = os.path.join(output_dir, 'organ_doses.csv')
        if os.path.exists(organ_doses_csv):
            try:
                import pandas as pd
                df = pd.read_csv(organ_doses_csv)

                organ_doses = {}
                for _, row in df.iterrows():
                    organ_name = row['organ']
                    organ_doses[organ_name] = {
                        'volume_cm3': float(row['volume_cm3']),
                        'absorbed_dose_mgy': float(row['absorbed_dose_mgy']),
                        'effective_dose_msv': float(row['effective_dose_msv']),
                        'mean_hu': float(row['mean_hu'])
                    }

                total_dose = df['effective_dose_msv'].sum()
                total_ctdi = df['absorbed_dose_mgy'].sum()

                # Determine risk category
                if total_dose < 1.0:
                    risk = "Minimal Risk"
                elif total_dose < 10.0:
                    risk = "Low Risk"
                elif total_dose < 50.0:
                    risk = "Moderate Risk"
                else:
                    risk = "Elevated Risk"

                dose_summary = {
                    'total_effective_dose_msv': total_dose,
                    'total_ctdivol_mgy': total_ctdi,
                    'risk_category': risk,
                    'equivalent_background_months': (total_dose / 3.0) * 12,
                    'organ_doses': organ_doses
                }
            except:
                pass

    if dose_summary:
        job['dose_summary'] = dose_summary

    # Get annotated images
    slices_dir = os.path.join(output_dir, 'annotated_slices')
    if os.path.exists(slices_dir):
        images = sorted([f for f in os.listdir(slices_dir) if f.endswith('.png')])
        job['images'] = images
        job['slices_dir'] = slices_dir

    # Organ colors from color_map
    try:
        from color_map import ORGAN_COLORS
        job['organ_colors'] = {k: v['hex'] for k, v in ORGAN_COLORS.items()}
    except:
        job['organ_colors'] = {}

@app.route('/api/status/<job_id>')
def status(job_id):
    """Get job status"""
    if job_id not in jobs:
        return jsonify({'error': 'Job not found'}), 404

    job = jobs[job_id]
    return jsonify({
        'job_id': job_id,
        'status': job['status'],
        'progress': job['progress'],
        'message': job['message'],
        'logs': job.get('logs', '')
    })

@app.route('/api/results/<job_id>')
def results(job_id):
    """Get processing results"""
    if job_id not in jobs:
        return jsonify({'error': 'Job not found'}), 404

    job = jobs[job_id]

    if job['status'] != 'completed':
        return jsonify({'error': 'Job not completed'}), 400

    return jsonify({
        'dose_summary': job.get('dose_summary'),
        'organ_colors': job.get('organ_colors')
    })

@app.route('/api/images/<job_id>')
def images(job_id):
    """Get list of annotated images"""
    if job_id not in jobs:
        return jsonify({'error': 'Job not found'}), 404

    job = jobs[job_id]
    return jsonify({'files': job.get('images', [])})

@app.route('/api/image/<job_id>/<filename>')
def serve_image(job_id, filename):
    """Serve an annotated image"""
    if job_id not in jobs:
        return jsonify({'error': 'Job not found'}), 404

    job = jobs[job_id]
    if 'slices_dir' in job and filename in job.get('images', []):
        return send_file(os.path.join(job['slices_dir'], filename))

    return jsonify({'error': 'Image not found'}), 404

@app.route('/api/cleanup/<job_id>', methods=['DELETE'])
def cleanup(job_id):
    """Clean up job files"""
    if job_id in jobs:
        job = jobs[job_id]
        if 'temp_dir' in job:
            shutil.rmtree(job['temp_dir'], ignore_errors=True)
        del jobs[job_id]

    return jsonify({'status': 'deleted'})

if __name__ == '__main__':
    print("="*70)
    print("CT ABDOMEN ORGAN ANNOTATOR WITH AI DOSE ESTIMATION")
    print("="*70)
    print("\nStarting server...")
    print("Open your browser and go to: http://localhost:5000")
    print("\nPress Ctrl+C to stop")
    print("="*70 + "\n")

    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
