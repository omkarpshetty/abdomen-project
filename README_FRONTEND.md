# CT Abdomen Organ Annotator with AI Dose Estimation - Frontend Setup

## Quick Start

This is the complete frontend for the CT Abdomen Organ Annotator with integrated AI dose estimation.

## Installation

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   pip install -r requirements_frontend.txt
   ```

2. **Start the server:**
   ```bash
   python server.py
   ```

3. **Open your browser:**
   Navigate to: `http://localhost:5000`

## How It Works

The frontend connects to the Flask backend server which:

1. **Receives DICOM files** from your browser
2. **Runs organ segmentation** using TotalSegmentator
3. **Calculates AI dose estimates** using the ensemble model (Random Forest + XGBoost)
4. **Generates annotated images** with colored organ overlays
5. **Returns dose results** including:
   - Total effective dose (mSv)
   - CTDIvol (mGy)
   - Risk category
   - Background radiation equivalent
   - Per-organ doses and volumes

## Features

✅ **Drag & drop DICOM folder upload**
✅ **Real-time processing progress**
✅ **Interactive slice viewer** with navigation controls
✅ **Organ legend** with color mapping
✅ **AI dose estimation summary** cards
✅ **Detailed organ dose table**
✅ **Downloadable JSON report**
✅ **Responsive design** - works on desktop and mobile

## File Structure

```
frontend/
  public/
    index.html    # Main UI with embedded CSS
    app.js        # Frontend JavaScript logic

server.py         # Flask backend API
ai_dose_system.py # AI dose estimation system
color_map.py      # Organ color definitions
src/              # Backend modules
```

## API Endpoints

- `POST /api/upload` - Upload DICOM files
- `POST /api/process/<job_id>` - Start processing
- `GET /api/status/<job_id>` - Get processing status
- `GET /api/results/<job_id>` - Get dose results
- `GET /api/images/<job_id>` - Get annotated image list
- `GET /api/image/<job_id>/<filename>` - Serve annotated image

## VS Code Launch

To run in VS Code:

1. Open terminal in VS Code (Ctrl+`)
2. Activate virtual environment:
   ```bash
   # Windows
   .venv\Scripts\activate
   
   # Mac/Linux
   source .venv/bin/activate
   ```
3. Run the server:
   ```bash
   python server.py
   ```
4. Click the localhost link in the terminal output

## Browser Requirements

- Modern browser with ES6 support
- Chrome, Firefox, Safari, or Edge (latest versions)
- File API support for folder upload

## Notes

- The annotated images are sized correctly (max-width: 600px) to fit properly in the viewer
- Dose estimation results are displayed prominently with clear metrics
- All processing happens server-side for security and performance
- Temporary files are cleaned up automatically after processing
