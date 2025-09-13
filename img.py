import cv2
from yolov8_onnx import DetectEngine

# Path ke model hasil convert
model_path = "best.onnx"

# Load engine
engine = DetectEngine(model_path)



# Baca gambar
image_path = "test.jpg"
img = cv2.imread(image_path)

# Inference
results = engine.detector(img)

bboxes, scores, class_ids = results

# Loop hasil & gambar bounding box
for box, score, class_id in zip(bboxes, scores, class_ids):
    if score < 0.5:  # threshold
        continue
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    label = f"ID:{class_id} {score:.2f}"
    cv2.putText(img, label, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

# Tampilkan hasil
cv2.imshow("YOLOv8n Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Simpan hasil
cv2.imwrite("result.jpg", img)
