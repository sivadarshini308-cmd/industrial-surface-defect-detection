# Industrial Surface Defect Detection

## Project Overview
This project detects industrial steel surface defects using Deep Learning techniques.

## Technologies Used
- Python
- TensorFlow / Keras
- CNN
- EfficientNetB0
- OpenCV
- Flask
- Matplotlib

## Defect Classes
1. Crazing
2. Inclusion
3. Patches
4. Pitted Surface
5. Rolled-in Scale
6. Scratches

## Features
- Single Image Prediction
- Batch Image Prediction
- Confusion Matrix Evaluation
- Grad-CAM Visualization
- Conveyor Belt Simulation
- Quality Control Report Generation

## Installation
Install the required packages:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python app.py
```

Open the local Flask URL shown in the terminal.

## Dataset
The project uses the NEU-CLS steel surface defect dataset. Download and place it in the appropriate dataset folder before running the training or evaluation scripts.