# An End-to-End Deep Learning Framework for Precision Breast Cancer Detection

## 1. Project Description

This project presents an end-to-end deep learning framework for precision breast cancer detection using the CBIS-DDSM mammography dataset.

The proposed framework integrates:
- EECF-UNet – Enhanced pectoral muscle segmentation.
- MSCNN – Multi-scale feature extraction.
- DALNN – Attention-based classification.

## 2. Dataset Information

- **Dataset:** CBIS-DDSM
- **Total Images:** 10,239
- **Classes:** Benign and Cancerous
- **Image Size:** 256 × 256 pixels

### Dataset Download

The CBIS-DDSM dataset is not included in this GitHub repository because of its large storage requirements. It can be downloaded from the official Cancer Imaging Archive (TCIA) website:

**Dataset Link:** https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset

After downloading and extracting the dataset, update the dataset path in `main.py` according to your local directory.

## 3. Project Structure

```text
CBIS-DDSM-Breast-Cancer-Detection/
│
├── figures/
│
├── main.py
├── models.py
├── result.py
├── README.md
└── requirements.txt
```

**Note:** The dataset is downloaded separately and is not stored in this repository.

## 4. Image Preprocessing

The preprocessing pipeline includes:
1. Image resizing.
2. Contrast enhancement using CLAHE.
3. Anisotropic diffusion filtering.
4. Image fusion.
5. Sobel edge detection.

## 5. Dataset Splitting

- Training set: 80%
- Testing set: 20%
- Random seed: 42
- Splitting method: Stratified random sampling.

## 6. Model Architecture

The proposed framework consists of:

1. EECF-UNet for enhanced pectoral muscle segmentation.
2. MSCNN for multi-scale feature extraction.
3. DALNN for attention-based classification.

## 7. Software Requirements

The project is implemented using Python and the following libraries:

| Library | Purpose |
|---|---|
| NumPy | Numerical computations |
| Pandas | Dataset handling |
| Matplotlib | Result visualization |
| OpenCV | Image processing |
| Scikit-learn | Dataset splitting and evaluation |
| SciPy | Statistical analysis |
| PyTorch | Deep learning and segmentation |
| TensorFlow | Attention-based classification |
| Pillow | Image handling |
| Seaborn | Statistical visualization |
| Scikit-image | Image processing |

## 8. Installation

### Step 1: Install Python

Install Python and configure your Python environment.

### Step 2: Install Required Libraries

Run the following command in your terminal:

```bash
pip install -r requirements.txt
```

### Step 3: Install Dependencies Individually (Optional)

```bash
pip install numpy pandas matplotlib opencv-python scikit-learn scipy torch tensorflow Pillow seaborn scikit-image
```

## 9. Execution

Run the main program:

```bash
python main.py
```

## 10. Performance Evaluation

The proposed framework evaluates performance using:

- Accuracy
- Precision
- Recall
- Specificity
- F1-score
- Matthews Correlation Coefficient (MCC)
- Intersection over Union (IoU)
- Dice Coefficient
- ROC-AUC

## 11. Result Visualization

The project generates the following visualizations:

- Confusion Matrix
- ROC Curve
- Classification Performance Comparison
- Segmentation Performance Comparison
- Loss Comparison
- Time Complexity Analysis
- Space Complexity Analysis
- Statistical T-test Visualization

Generated result figures are organized in the `results/` directory when saved by the result script.

## 12. How to Run

1. Download and prepare the CBIS-DDSM dataset.
2. Place the dataset in the `dataset/` directory.
3. Install all required dependencies.
4. Execute `main.py`.
5. View the evaluation results and generated plots.

## 13. Code Availability

The source code, model implementations, preprocessing procedures, and evaluation scripts are available in this GitHub repository.

**GitHub Repository:** [Insert your GitHub repository URL]

## 14. License

This project is intended for academic and research purposes.