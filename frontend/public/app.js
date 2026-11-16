// Global state
let currentSlice = 0;
let totalSlices = 0;
let imageFiles = [];
let doseResults = null;

// File selection handler
document.getElementById('fileInput').addEventListener('change', function(e) {
    const files = Array.from(e.target.files);
    const dicomFiles = files.filter(f => f.name.toLowerCase().endsWith('.dcm'));

    if (dicomFiles.length === 0) {
        alert('Please select a folder containing DICOM (.dcm) files');
        return;
    }

    const fileList = document.getElementById('fileList');
    fileList.innerHTML = `
        <p style="color: #48bb78; font-weight: 600;">
            ✓ Found ${dicomFiles.length} DICOM files
        </p>
        <p style="color: #718096; font-size: 0.9rem;">
            ${files[0].webkitRelativePath.split('/')[0]}
        </p>
    `;

    document.getElementById('processBtn').style.display = 'inline-block';
    window.dicomFiles = dicomFiles;
});

// Process files
async function processFiles() {
    if (!window.dicomFiles || window.dicomFiles.length === 0) {
        alert('Please select DICOM files first');
        return;
    }

    // Show processing section
    document.getElementById('uploadSection').style.display = 'none';
    document.getElementById('processingSection').style.display = 'block';

    try {
        // Upload files to server
        updateProgress(10, 'Uploading DICOM files...');
        const formData = new FormData();
        window.dicomFiles.forEach(file => {
            formData.append('files', file);
        });

        const uploadResponse = await fetch('/api/upload', {
            method: 'POST',
            body: formData
        });

        if (!uploadResponse.ok) {
            throw new Error('Upload failed');
        }

        const uploadData = await uploadResponse.json();
        const jobId = uploadData.job_id;

        // Start processing
        updateProgress(20, 'Starting organ segmentation and AI dose estimation...');
        await fetch(`/api/process/${jobId}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ with_dose: true })
        });

        // Poll for status
        await pollStatus(jobId);

    } catch (error) {
        console.error('Processing error:', error);
        alert('Error processing files: ' + error.message);
        reset();
    }
}

// Poll processing status
async function pollStatus(jobId) {
    const interval = setInterval(async () => {
        try {
            const response = await fetch(`/api/status/${jobId}`);
            const data = await response.json();

            updateProgress(data.progress, data.message);

            // Display logs if available
            if (data.logs) {
                const logsDiv = document.getElementById('processingLogs');
                if (logsDiv) {
                    logsDiv.innerHTML = '<pre style="max-height: 300px; overflow-y: auto; background: #1a1a1a; color: #0f0; padding: 10px; border-radius: 4px; font-size: 0.85rem; font-family: monospace;">' +
                                       data.logs.replace(/</g, '&lt;').replace(/>/g, '&gt;') + '</pre>';
                }
            }

            if (data.status === 'completed') {
                clearInterval(interval);
                await loadResults(jobId);
            } else if (data.status === 'failed') {
                clearInterval(interval);
                // Show error in frontend
                const logsDiv = document.getElementById('processingLogs');
                if (logsDiv && data.logs) {
                    logsDiv.innerHTML = '<div style="background: #8B0000; color: #fff; padding: 15px; border-radius: 4px; margin-top: 10px;"><strong>ERROR:</strong><pre style="margin-top: 10px; overflow-y: auto; max-height: 400px; background: #1a1a1a; color: #ff6b6b; padding: 10px;">' +
                                       data.logs.replace(/</g, '&lt;').replace(/>/g, '&gt;') + '</pre></div>';
                }
                throw new Error(data.message || 'Processing failed');
            }
        } catch (error) {
            clearInterval(interval);
            console.error('Status polling error:', error);
            document.getElementById('statusText').style.color = '#ff4444';
            document.getElementById('statusText').textContent = 'Error: ' + error.message;
        }
    }, 2000);
}

// Update progress bar
function updateProgress(percent, message) {
    document.getElementById('progressFill').style.width = percent + '%';
    document.getElementById('statusText').textContent = message;
}

// Load results
async function loadResults(jobId) {
    try {
        // Get results
        const response = await fetch(`/api/results/${jobId}`);
        const results = await response.json();

        // Get annotated images
        const imagesResponse = await fetch(`/api/images/${jobId}`);
        const images = await imagesResponse.json();

        // Display results
        displayResults(results, images, jobId);

    } catch (error) {
        console.error('Error loading results:', error);
        alert('Error loading results: ' + error.message);
        reset();
    }
}

// Display results
function displayResults(results, images, jobId) {
    doseResults = results;
    imageFiles = images.files || [];
    totalSlices = imageFiles.length;
    currentSlice = 0;
    window.currentJobId = jobId;

    // Show results section
    document.getElementById('processingSection').style.display = 'none';
    document.getElementById('resultsSection').style.display = 'block';

    // Display dose summary
    if (results.dose_summary) {
        const ds = results.dose_summary;
        document.getElementById('totalDose').textContent = ds.total_effective_dose_msv.toFixed(2) + ' mSv';
        document.getElementById('ctdiValue').textContent = ds.total_ctdivol_mgy.toFixed(2) + ' mGy';
        document.getElementById('riskCategory').textContent = ds.risk_category;
        document.getElementById('backgroundEq').textContent = ds.equivalent_background_months.toFixed(1) + ' months';

        // Populate organ doses table
        const tbody = document.getElementById('organDosesTable').querySelector('tbody');
        tbody.innerHTML = '';

        Object.entries(ds.organ_doses).forEach(([organ, data]) => {
            const row = tbody.insertRow();
            row.innerHTML = `
                <td><strong>${organ}</strong></td>
                <td>${data.volume_cm3.toFixed(1)}</td>
                <td>${data.absorbed_dose_mgy.toFixed(2)}</td>
                <td>${data.effective_dose_msv.toFixed(3)}</td>
            `;
        });
    }

    // Display organ legend
    const legend = document.getElementById('organLegend');
    const organColors = results.organ_colors || {};
    legend.innerHTML = Object.entries(organColors).map(([organ, color]) => `
        <div class="legend-item">
            <div class="legend-color" style="background-color: ${color}"></div>
            <span>${organ}</span>
        </div>
    `).join('');

    // Load first image
    if (imageFiles.length > 0) {
        loadSlice(0);
    }
}

// Navigate slices
function loadSlice(index) {
    if (index < 0 || index >= totalSlices) return;

    currentSlice = index;
    document.getElementById('ctImage').src = `/api/image/${window.currentJobId}/${imageFiles[index]}`;
    document.getElementById('sliceInfo').textContent = `Slice ${index + 1} / ${totalSlices}`;
}

function previousSlice() {
    loadSlice(currentSlice - 1);
}

function nextSlice() {
    loadSlice(currentSlice + 1);
}

// Download report
function downloadReport() {
    if (!doseResults) return;

    const dataStr = JSON.stringify(doseResults, null, 2);
    const blob = new Blob([dataStr], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `dose_report_${new Date().toISOString()}.json`;
    a.click();
}

// Reset
function reset() {
    currentSlice = 0;
    totalSlices = 0;
    imageFiles = [];
    doseResults = null;
    window.dicomFiles = null;
    window.currentJobId = null;

    document.getElementById('fileInput').value = '';
    document.getElementById('fileList').innerHTML = '';
    document.getElementById('processBtn').style.display = 'none';

    document.getElementById('resultsSection').style.display = 'none';
    document.getElementById('processingSection').style.display = 'none';
    document.getElementById('uploadSection').style.display = 'block';
}
