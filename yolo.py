# Install dulu kalau belum
# pip install ultralytics opencv-python

import cv2
from ultralytics import YOLO

# Load model YOLOv8 (bisa ganti 'yolov8n.pt' dengan 'yolov8s.pt' atau lainnya)
model = YOLO("best.pt")

# Buka kamera laptop (0 biasanya kamera default)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Inference
    results = model(frame, stream=True)

    # Gambar bounding box di frame
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])   # koordinat box
            cls = int(box.cls[0])                   # kelas
            conf = float(box.conf[0])               # confidence

            label = f"{model.names[cls]} {conf:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("YOLOv8 Real-Time Detection", frame)

    # Tekan 'q' untuk keluar
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
