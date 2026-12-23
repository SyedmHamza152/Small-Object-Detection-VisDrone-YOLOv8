# Small Object Detection Using YOLOv8
### Baseline vs Fine-Tuned Model on VisDrone2019-DET

## Project Overview

This project investigates the performance of YOLOv8 for small object detection in aerial images using the **VisDrone2019-DET dataset**. The main objective is to compare a pretrained YOLOv8n model with a fine-tuned YOLOv8n model and evaluate how domain-specific training improves object detection in challenging aerial environments.

The complete implementation, training, evaluation, and visualization workflow was performed using **Jupyter Notebook**.

## Objectives

- Evaluate the pretrained YOLOv8n model as a baseline.
- Fine-tune YOLOv8n on the VisDrone training dataset.
- Compare baseline and fine-tuned detection performance.
- Evaluate precision, recall, mAP@0.5, and mAP@0.5:0.95.
- Compare inference time and FPS.
- Visualize predictions against ground-truth bounding boxes.
- Demonstrate object detection on aerial traffic video.

## Dataset

**Dataset:** VisDrone2019-DET

The dataset contains aerial images captured from drones in different urban and traffic environments.

| Dataset Split | Images |
|---|---:|
| Training | 6,471 |
| Validation | 548 |
| Testing | 1,610 |
| **Total** | **8,629** |

### Object Classes

The dataset contains 10 object categories:

1. Pedestrian
2. People
3. Bicycle
4. Car
5. Van
6. Truck
7. Tricycle
8. Awning-tricycle
9. Bus
10. Motor

The training split was used for fine-tuning, the validation split for monitoring model performance, and the test split for final evaluation.

## Technologies Used

- Python
- Jupyter Notebook
- PyTorch
- Ultralytics YOLOv8
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Model Development

### 1. Baseline Model

The pretrained YOLOv8n model was used without additional VisDrone training. Its predictions were evaluated on the VisDrone test dataset.

### 2. Fine-Tuned Model

The same YOLOv8n architecture was fine-tuned using the VisDrone training dataset.

**Training Configuration:**

| Parameter | Value |
|---|---|
| Model | YOLOv8n |
| Epochs | 30 |
| Image Size | 640 × 640 |
| Batch Size | 4 |
| Device | NVIDIA GPU |
| Optimizer | Ultralytics default |
| Dataset | VisDrone2019-DET |

The best-performing weights were saved as `best.pt`.

## Results and Performance Comparison

### Baseline vs Fine-Tuned Model

The following comparison uses six common object categories shared between the COCO-pretrained model and VisDrone. These are custom evaluation results, calculated using the same test images and evaluation procedure.

| Metric | Baseline | Fine-Tuned |
|---|---:|---:|
| Precision | 37.44% | 51.51% |
| Recall | 3.72% | 28.80% |
| mAP@0.5 | 5.54% | 29.12% |
| mAP@0.5:0.95 | 3.07% | 16.46% |
| Inference Time | 22.37 ms | 22.18 ms |
| FPS | 44.70 | 45.09 |

**Key Findings:**

- Fine-tuning improved mAP@0.5 from 5.54% to 29.12%.
- mAP@0.5:0.95 increased from 3.07% to 16.46%.
- Recall improved considerably, showing fewer missed detections.
- The fine-tuned model maintained almost the same inference speed as the baseline.

### Official 10-Class Test Evaluation

The fine-tuned model was also evaluated across all 10 VisDrone categories using the Ultralytics validation framework.

| Metric | Fine-Tuned Model |
|---|---:|
| Precision | 36.14% |
| Recall | 27.71% |
| mAP@0.5 | 24.32% |
| mAP@0.5:0.95 | 13.42% |
| Inference Time | 4.3 ms |

*Note: The six-category comparison and official 10-class evaluation use different evaluation procedures and should be interpreted separately.*

## Visual Results

The project includes five test-image comparisons showing:

- Ground-truth bounding boxes.
- Baseline YOLOv8n predictions.
- Fine-tuned YOLOv8n predictions.
- Predicted object classes and confidence scores.

### Training and Evaluation Graphs

The generated visualizations include:

- Training and validation box loss.
- Classification loss.
- Distribution Focal Loss (DFL).
- Fine-tuned model training performance.
- Baseline vs fine-tuned performance comparison.
- Inference speed comparison.

## Real-Time Video Demonstration

A video demonstration was created using aerial traffic footage. The fine-tuned YOLOv8n model detects and labels objects in the video with bounding boxes and confidence scores.

**Demo file:** `finetuned_visdrone_demo.mp4`

## Project Structure

```text
Small-Object-Detection-YOLOv8/
│
├── notebooks/
│   └── Computer_Vision_Assignment_2.ipynb
│
├── comparison_results/
│   ├── comparison_1.png
│   ├── comparison_2.png
│   ├── comparison_3.png
│   ├── comparison_4.png
│   └── comparison_5.png
│
├── assignment_graphs/
│   ├── box_loss.png
│   ├── classification_loss.png
│   ├── dfl_loss.png
│   ├── training_performance.png
│   ├── baseline_vs_finetuned_performance.png
│   └── inference_speed_comparison.png
│
├── weights/
│   └── best.pt
│
├── visdrone_training.yaml
├── finetuned_visdrone_demo.mp4
└── README.md
```

*Folder names can be adjusted to match the final uploaded repository.*

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

### 2. Install Dependencies

```bash
pip install ultralytics opencv-python matplotlib pandas numpy scikit-learn torch torchvision jupyter
```

### 3. Download the Dataset

Download the VisDrone2019-DET dataset and organize its training, validation, and testing folders according to the dataset configuration.

Update the dataset path in `visdrone_training.yaml`.

### 4. Open Jupyter Notebook

```bash
jupyter notebook
```

Open the project notebook and run the cells in sequence.

### 5. Load the Fine-Tuned Model

```python
from ultralytics import YOLO

model = YOLO("weights/best.pt")
```

### 6. Run Object Detection

```python
results = model.predict(
    source="test_image.jpg",
    conf=0.25,
    save=True
)
```

## Conclusion

The experimental results demonstrate that fine-tuning a pretrained YOLOv8n model on VisDrone data significantly improves its ability to detect objects in aerial traffic scenes. The fine-tuned model achieved considerably higher precision, recall, and mAP scores than the baseline across six common object categories while maintaining comparable inference speed.

This project highlights the importance of domain-specific training for improving small-object detection in challenging aerial environments.

## Author

**AI / Computer Vision Project**

Developed as part of the Computer Vision course assignment.

