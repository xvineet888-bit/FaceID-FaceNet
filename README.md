
# FaceID - FaceNet Recognition System

A Python-based face identification project with a Flask web dashboard, image-based identification, and real-time webcam recognition using FaceNet.

**Developer:** Vineet Yadav  
**Language:** Python 3.10  
**Project Status:** Academic / Experimental Project

## Dashboard Preview

![FaceID Dashboard](docs/screenshots/dashboard.webp)

## Features

- Face detection using MTCNN.
- Face recognition using FaceNet (InceptionResnetV1).
- 512-dimensional normalized face embedding generation.
- Face matching using cosine distance.
- Open-set identification with unknown face rejection.
- Image-based face identification.
- Group image recognition.
- Real-time webcam recognition.
- Flask-based web dashboard.
- Recognition history and analytics.
- Person management.
- Dataset backup and restoration.
- Local dataset and LFW evaluation.
- Automated tests using pytest.

## Technology Stack

- Python 3.10
- Flask
- OpenCV
- PyTorch
- Torchvision
- facenet-pytorch
- MTCNN
- FaceNet (VGGFace2 pretrained model)
- Pillow
- NumPy
- scikit-learn
- Joblib
- Pandas
- Matplotlib
- SQLite
- HTML, CSS and JavaScript

## Project Setup

### 1. Open the project directory

Clone the repository and open the project directory:

```bash
git clone https://github.com/xvineet888-bit/FaceID-FaceNet.git
cd FaceID-FaceNet
```

### 2. Create a virtual environment

```powershell
py -3.10 -m venv .venv-facenet
```

### 3. Activate it

**Windows PowerShell:**

```powershell
.\.venv-facenet\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**Note:** The pretrained FaceNet and MTCNN model weights may be downloaded automatically during initial execution. An internet connection may be required.

## Run the Web Application

Start the Flask dashboard:

```bash
python app.py
```

Open your browser:

```text
http://127.0.0.1:5000
```

## Dataset Setup

Personal face images and biometric encodings should not be distributed publicly.

To use your own dataset, organize images by identity:

```text
data/
    raw/
        Person_1/
            image1.jpg
            image2.jpg
        Person_2/
            image1.jpg
            image2.jpg
```

Use clear, properly labelled images containing one face per image.

Generate FaceNet embeddings:

```bash
python -m src.prepare_dataset
```

Existing dlib encodings are incompatible with FaceNet and must be regenerated.

## Model Specifications

| Parameter | Specification |
|---|---|
| Face detector | MTCNN |
| Recognition model | FaceNet |
| Architecture | InceptionResnetV1 |
| Pretrained dataset | VGGFace2 |
| Embedding dimensions | 512 |
| Distance metric | Cosine distance |
| Local matching threshold | 0.25 |
| Minimum detection confidence | 0.95 |
| Processing device | CPU |

## Model Evaluation

The system supports evaluation using registered face images and precomputed LFW FaceNet embeddings.

The LFW evaluation requires separately prepared dataset files.

Evaluation metrics include identification accuracy, unknown face rejection, false acceptance rate and processing time.

## Research Features

- LFW dataset evaluation.
- Visual recognition demonstrations.
- Comparative analysis of dlib, FaceNet and ArcFace.
- Recognition performance and processing-time analysis.

### Optional LFW Configuration

Place the separately prepared FaceNet embeddings in:

```text
data/lfw/
    facenet_gallery_encodings.npy
    facenet_gallery_labels.npy
    facenet_test_encodings.npy
    facenet_test_labels.npy
```

For the visual Research Demo, configure these environment variables
in PowerShell before starting the application:

```powershell
$env:LFW_METADATA_DIR = "path/to/metadata"
$env:LFW_SPLIT_PATH = "path/to/lfw_split_indices.npz"
$env:LFW_DATASET_DIR = "path/to/lfw/images"
```

The metadata directory must contain `lfw_image_paths.npy` and
`lfw_labels.npy`.

Use only trusted research files with matching embeddings, labels
and dataset splits. The research dataset and precomputed embeddings
are not distributed with this repository.

The core application can operate without the optional LFW dataset.

## Dashboard

- Overview and live webcam recognition
- Individual and group image recognition
- Registered person management
- Recognition history and analytics
- Local model evaluation
- LFW evaluation and Research Demo
- Model Comparison
- System management, backup and restoration

## Security and Deployment

This application is designed for local academic and experimental use.

It does not include user authentication and must not be exposed
directly to the public internet.

The application generates its own local secret key and database.
Personal photographs, biometric embeddings, recognition history,
model weights and private datasets are excluded from version control.

## Testing Status

All 17 automated tests passed in the existing Windows development
environment. A fresh installation has not yet been independently
verified.

## Run Tests

```bash
python -m pytest -q
```

## Important Limitations

- Recognition depends on input image quality and registered face data.
- Recognition performance may vary with lighting, facial orientation, occlusion and image resolution.
- Experimental evaluation does not guarantee reliable performance in uncontrolled real-world environments.
- The project does not include a law-enforcement or criminal-record database.
- It does not provide anti-spoofing or liveness detection.
- Results should be treated as experimental and should not be used as the sole basis for identifying a person in consequential situations.

## Privacy

Personal face photographs, biometric encodings, local databases and secret keys must not be included in public repository releases. Users should only process facial data with appropriate permission and safeguards.

## Credits

This project includes work adapted from the upstream project acknowledged in [CREDITS.md](CREDITS.md). Please refer to that file and the included LICENSE for attribution and licensing information.

---

**Developed by Vineet Yadav**





