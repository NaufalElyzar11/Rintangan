import cv2
from yolov8_onnx import DetectEngine

# Path ke model hasil convert
model_path = "best.onnx"

# Load engine
engine = DetectEngine(model_path)

# Buka webcam (0 = default cam, bisa ganti 1,2 kalau ada beberapa kamera)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Tidak bisa membuka webcam")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Inference
    bboxes, scores, class_ids = engine.detector(frame)

    # Gambar hasil deteksi
    for box, score, class_id in zip(bboxes, scores, class_ids):
        if score < 0.5:  # threshold
            continue
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"ID:{class_id} {score:.2f}"
        cv2.putText(frame, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Tampilkan hasil
    cv2.imshow("YOLOv8n Webcam Detection", frame)

    # Tekan 'q' untuk keluar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
