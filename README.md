# DL-MODEL-TO-PREDICT-HUMAN-ACTIONS
# Human Activity Classification: Standing (Static) vs. Walking

A computer vision deep learning project built with **PyTorch** and **OpenCV** to classify human activity into **Standing (Static)** and **Walking**, demonstrated on a real-time video stream.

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
- `train_and_evaluate.ipynb` — Google Colab notebook for data augmentation, MobileNetV2 training, and evaluation metrics.
- `extract_frames.py` — OpenCV utility script used to extract evenly spaced frames from raw video clips.
- `video_inference.py` — Real-time video stream / webcam inference script combining YOLOv8 person cropping and MobileNetV2 classification.
- `best_activity_model.pth` — Saved PyTorch weights for the trained classifier.
- `output_demo.mp4` — Sample output video demonstrating live bounding box detection and activity classification.
- `requirements.txt` — Required Python dependencies.

## How to Run Locally
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run video inference:**
   * By default, `video_inference.py` reads `test_video.mp4` and writes `output_demo.mp4`. To use a live webcam instead, change `video_source = 0` inside `video_inference.py`.
   ```bash
   python video_inference.py
   ```
   *(Press `q` at any time to stop the video window.)*

## Observations & Limitations
- **Two-Stage Inference Improvement:** Full-frame image classification struggles when the subject is far from the camera because background scenery dominates the `224×224` input. Adding `YOLOv8n` person cropping isolates the subject's body posture and makes predictions noticeably more stable.
- **Single-Frame vs. Temporal Motion:** Because the classifier evaluates individual frames rather than motion across time, back-view walking (where one leg occludes the other mid-stride) can briefly resemble a static standing pose. Extending this pipeline to a sequence model (such as a CNN + LSTM or keypoint velocity tracking) would capture temporal movement directly.
