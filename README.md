# Face-Based Employee Check-in System

Face-Based Employee Check-in System with streamlit

## Overview
**Key Features:**
- 🎯 **Real-time Face Recognition**: Uses pre-trained FaceNet model for accurate face embeddings
- 📊 **Visual Employee Dashboard**: Interactive 3D visualization of face embeddings using PCA/t-SNE
- 📷 **Camera Integration**: Live camera capture for seamless check-in experience
- 🔍 **Similarity Search**: FAISS-powered efficient face matching with customizable thresholds
- 📈 **Interactive Analytics**: Plotly-based 3D scatter plots showing face similarity relationships
- 👥 **Multi-Employee Support**: Handles multiple employees with avatar display and status tracking

**Technology Stack:**
- **Frontend**: Streamlit for web interface
- **ML Models**: FaceNet (InceptionResnetV1) for face embeddings
- **Search Engine**: FAISS for fast similarity search
- **Computer Vision**: OpenCV for camera operations
- **Visualization**: Plotly for 3D interactive plots

## Setup and Run

### 1. Local setup
```bash
# Clone repository
git clone <repo-url>
cd "Face-Based Employee Check-in System"

# Install requirements
pip install -r requirements.txt

```

### 2. Run

```bash
# Pre-processing data
python preprocess.py

# Run the app
streamlit run app.py
```

## Access web app
After running above steps, you can test the web through these URLs:
```
**Local URL**: http://localhost:8501
**Network URL**: http://10.29.128.79:8501
```
## Structure

```
Face-Based Employee Check-in System/
├── app.py                 
├── requirements.txt       
├── Dataset/
└── README.md
```


