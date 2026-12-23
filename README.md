# DL-MODEL-TO-PREDICT-HUMAN-ACTIONS
# Human Activity Classification: Standing (Static) vs. Walking

A  deep learning model built with **PyTorch** and **OpenCV** to classify human activity into **Standing** and **Walking**, demonstrated on a real-time video stream.

## Approach & Architecture
Because the dataset contains ~100 images per class, training a convolutional neural network from scratch would quickly overfit. Instead, I used **transfer learning** paired with a two-stage inference pipeline:

1. **Person Detection (`YOLOv8n`):** During video inference, a lightweight pretrained YOLOv8 nano detector locates the person in each frame and crops the bounding box so background clutter does not distract the classifier.
2. **Activity Classifier (`MobileNetV2`):** A pretrained ImageNet `MobileNetV2` backbone (with frozen convolutional feature layers) extracts posture features, feeding into a custom classifier head (`Dropout(0.3)` → `Linear(1280, 2)`).
3. **Temporal Smoothing:** Predictions are averaged over a 5-frame sliding window to prevent rapid label flickering across consecutive frames.

## Dataset & Preprocessing
- **Classes:** `standing` (100 images) and `walking` (100 images), extracted evenly from video clips using OpenCV.
- **Train / Validation Split:** 80% Training (160 images) / 20% Validation (40 images).
- **Preprocessing & Augmentation:** All images are resized to `224×224` and normalized with ImageNet mean and standard deviation. Training images use random resized crops, horizontal flips, ±15° rotations, and color jitter to improve generalization.

## Training & Evaluation Results
- **Training Setup:** 20 epochs on Google Colab (T4 GPU), `Adam` optimizer (`lr=1e-3`), batch size `16`, and `CrossEntropyLoss`.
- **Best Validation Accuracy:** **100% (40 / 40)**

### Classification Report (Validation Set)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Standing** | 1.00 | 1.00 | 1.00 | 20 |
| **Walking** | 1.00 | 1.00 | 1.00 | 20 |
| **Accuracy** | | | **1.00** | **40** |

### Confusion Matrix

| | Predicted: Standing | Predicted: Walking |
| :--- | :---: | :---: |
| **Actual: Standing** | 20 | 0 |
| **Actual: Walking** | 0 | 20 |

## Repository Structure
- `train_and_evaluate.ipynb` — Google colab notebook for data augmentation, MobileNetV2 training, and evaluation metrics.
- `extract_frames.py` — OpenCV utility script used to extract evenly spaced frames from raw video clips.
- `video_inference.py` — Real-time video stream script combining YOLOv8 person cropping and MobileNetV2 classification.
- `best_activity_model.pth` — Saved PyTorch weights for the trained classifier.
- `output_demo.mp4` — Sample output video demonstrating live activity classification.
- `requirements.txt` — Required Python dependencies.

## Observations & Limitations
- **Two-Stage Inference Improvement:** When the person is far from the camera background dominated the input which is in 224 x 224  input which makes image classification a bit hard . Adding Yolov8n isolates the the person's body posture and makes predictions
- **Single-Frame vs. Temporal Motion:** Classifier evalutes individual frames rather than motion which causes the model to predict standing even though the person is walking back where one leg is behind another which resembles standing pose
