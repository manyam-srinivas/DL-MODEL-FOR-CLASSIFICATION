import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from ultralytics import YOLO
from PIL import Image
from collections import deque
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Load your trained Standing/Walking classifier
model = models.mobilenet_v2(weights=None)
model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.classifier[1].in_features, 2)
)
model.load_state_dict(torch.load("best_activity_model.pth", map_location=device))
model.to(device).eval()

# 2. Load lightweight YOLOv8 nano detector to locate and crop the person
detector = YOLO("yolov8n.pt")

class_names = ['Standing (Static)', 'Walking']
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

cap = cv2.VideoCapture("test_video.mp4")
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
out = cv2.VideoWriter("output_demo.mp4", cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

prob_history = deque(maxlen=5)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Detect people (COCO class 0 = person)
    results = detector(frame, classes=[0], verbose=False)
    boxes = results[0].boxes.xyxy.cpu().numpy()

    if len(boxes) > 0:
        # Take the largest detected person box
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        x1, y1, x2, y2 = map(int, boxes[np.argmax(areas)])
        crop = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
    else:
        x1, y1, x2, y2 = 15, 15, 450, 65
        crop = frame

    rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    input_tensor = transform(Image.fromarray(rgb_crop)).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(input_tensor), dim=1).cpu().numpy()[0]
        prob_history.append(probs)

    avg_probs = np.mean(prob_history, axis=0)
    pred_idx = np.argmax(avg_probs)
    confidence = avg_probs[pred_idx] * 100
    label_text = f"{class_names[pred_idx]}: {confidence:.1f}%"

    color = (0, 200, 0) if pred_idx == 1 else (0, 165, 255)
    if len(boxes) > 0:
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label_text, (x1, max(30, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    else:
        cv2.putText(frame, label_text, (25, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    out.write(frame)
    cv2.imshow("Human Activity Inference", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print("Savedvideo to output_demo.mp4")
