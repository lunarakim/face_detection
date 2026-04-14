# Face Detection Project — Phase A: Data Preprocessing & Exploratory Data Analysis (EDA)

## Project Overview
This project focuses on **data preparation, exploratory data analysis (EDA), preprocessing, and initial face detection experiments** using the **CrowdHuman dataset**.

The main objective of **Phase A** is to prepare image data for future machine learning and deep learning models for **face detection, age prediction, and gender classification**.

The project includes:

- dataset extraction and loading
- image quality inspection
- image size and brightness analysis
- preprocessing and normalization
- face detection using Haar Cascade
- face detection using MTCNN
- age and gender prediction
- performance comparison of detection models

---

## Objective
The goal of this phase is to:

- analyze image quality
- verify file integrity
- inspect image dimensions and brightness
- standardize image size
- normalize pixel values
- prepare data for model training
- compare classical and deep learning face detectors

---

## Dataset
Dataset used: **CrowdHuman**

The dataset contains crowd scene images with multiple human faces.

Main folder structure:

```text
CrowdHuman_train03/
│
├── Images/
│   ├── image_1.jpg
│   ├── image_2.jpg
│   └── ...
│
├── CrowdHuman_preprocessed/
│   ├── image_1.npy
│   ├── image_2.npy
│   └── ...
```

---

## Libraries Used

The following Python libraries were used in this project:

```python
import zipfile
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tqdm
import glob
import time
from mtcnn import MTCNN
```

---

## Phase 1 — Data Extraction and Loading

The dataset is first extracted from the ZIP archive:

```python
with zipfile.ZipFile(zip_path, 'r') as z:
    z.extractall(extract_path)
```

This step unpacks all images into the working directory for further analysis.

The dataset folder is then inspected to verify that all image files are successfully extracted.

---

## Phase 2 — Exploratory Data Analysis (EDA)

### 1. Dataset Size
The total number of images is calculated:

```python
print("Total images:", len(os.listdir(image_dir)))
```

This helps understand the scale of the dataset.

---

### 2. Image Dimension Analysis
Image widths and heights are extracted from the first 2000 images:

```python
h, w = img.shape[:2]
```

The dimensions are stored in a DataFrame for descriptive analysis.

```python
df_sizes.describe()
```

### Result
The images vary significantly in both width and height.

This indicates that the dataset contains **non-uniform image sizes**, which may negatively affect model training speed and batch consistency.

---

### 3. Histogram Visualization
Histograms are used to visualize the distribution of image widths and heights.

These plots clearly show that image sizes are highly inconsistent.

### Conclusion
To ensure efficient training, all images should be resized to a fixed input size.

Chosen standard size:

```python
(224, 224)
```

This resolution is commonly used for CNN-based models.

---

### 4. Brightness Analysis
Average brightness is calculated by converting each image to grayscale:

```python
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
brightness = gray.mean()
```

A histogram is then plotted to inspect brightness distribution.

### Result
Brightness values are approximately normally distributed.

Most images fall within the medium brightness range.

This suggests that:

- images are not too dark
- images are not overexposed
- the dataset has healthy illumination diversity

This is beneficial for robust face detection models.

---

### 5. Visual Inspection
Several sample images are displayed to verify:

- correct file reading
- image quality
- color correctness
- absence of corrupted files

This manual check helps validate dataset integrity before preprocessing.

---

## Phase 3 — Image Preprocessing

The preprocessing pipeline includes the following steps.

---

### 1. Resize
All images are resized to:

```python
target_size = (224, 224)
```

This ensures all model inputs have the same dimensions.

---

### 2. Normalization
Pixel values are normalized from:

```python
0–255 → 0–1
```

using:

```python
img_norm = img_resized.astype(np.float32) / 255.0
```

Normalization improves training stability and convergence speed.

---

### 3. Saving Preprocessed Data
The processed images are saved as `.npy` files:

```python
np.save(save_path, img_norm)
```

This format allows faster loading during training compared to `.jpg`.

---

## Phase 4 — Face Detection Using Haar Cascade

The first detection method uses OpenCV Haar Cascade:

```python
face_cascade = cv2.CascadeClassifier(
    'haarcascade_frontalface_default.xml'
)
```

### Method
The images are converted to grayscale and passed to the detector:

```python
faces = face_cascade.detectMultiScale()
```

Bounding boxes are then drawn around detected faces.

### Advantages
- fast
- lightweight
- low computational cost

### Limitations
- less accurate in crowd scenes
- weaker small-face detection
- sensitive to face angle and lighting

---

## Phase 5 — Face Detection Using MTCNN

The second method uses **MTCNN**, a deep learning based detector.

```python
detector = MTCNN()
```

### Tuned Parameters

```python
min_face_size=12
scale_factor=0.7
thresholds=[0.5, 0.7, 0.7]
```

These parameters improve detection sensitivity for small faces.

### Advantages
- higher accuracy
- better performance in crowded scenes
- better small-face detection

### Limitation
- slower inference speed

---

## Phase 6 — Age and Gender Prediction

After face detection, detected faces are passed to pre-trained CNN models.

Models used:

```python
gender_net.caffemodel
age_net.caffemodel
```

### Output Classes

#### Gender
- Male
- Female

#### Age Groups
- (0-2)
- (4-6)
- (8-12)
- (15-20)
- (25-32)
- (38-43)
- (48-53)
- (60-100)

Each detected face receives an age and gender label.

---

## Phase 7 — Model Performance Comparison

Two models are compared:

- Haar Cascade
- MTCNN

Comparison metrics:

- total faces detected
- average faces per image
- average detection time per image (ms)

These metrics are visualized using bar plots.

---

## Results

### Haar Cascade
- faster
- lower computation time
- fewer detected faces

### MTCNN
- slower
- detects more faces
- higher accuracy in complex images

---

## Final Conclusion

This phase successfully completes:

- data extraction
- EDA
- preprocessing
- face detection experiments
- model comparison

The results show that **MTCNN provides better face detection performance**, especially for crowd images, while Haar Cascade remains computationally efficient.

This project creates a strong foundation for future phases involving:

- custom CNN training
- YOLO face detection
- transfer learning
- model evaluation

---

## Future Improvements

Possible next steps:

- data augmentation
- custom CNN face detector
- RetinaFace / YOLO implementation
- larger-scale benchmarking
- precision / recall evaluation
- confusion matrix for age and gender

---

## Author
Machine Learning / Computer Vision Academic Project