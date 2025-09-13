# pip install opencv-python
import cv2
from ultralytics import YOLO

model = YOLO('best.pt')
print(model.names)
webcamera = cv2.VideoCapture(0)

# Smoothing factor dan buffer box sebelumnya
alpha = 0.7
prev_boxes = []

# Fungsi smoothing
def smooth_box(new_box, prev_box, alpha=0.7):
    if prev_box is None:
        return new_box
    return [
        alpha * p + (1 - alpha) * n
        for p, n in zip(prev_box, new_box)
    ]

while True:
    success, frame = webcamera.read()
    if not success:
        break

    results = model.track(frame, classes=0, conf=0.8, imgsz=480, persist=True)
    boxes = results[0].boxes

    # Frame untuk ditampilkan
    display_frame = frame.copy()

    smoothed_boxes = []
    for i, box in enumerate(boxes):
        xyxy = box.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2]
        xyxy = smooth_box(xyxy, prev_boxes[i] if i < len(prev_boxes) else None, alpha)
        smoothed_boxes.append(xyxy)

        # Gambar kotaknya
        x1, y1, x2, y2 = map(int, xyxy)
        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(display_frame, f"ID {i}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    prev_boxes = smoothed_boxes

    # Tampilkan jumlah dan frame
    cv2.putText(display_frame, f"Total: {len(smoothed_boxes)}", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow("Live Camera (Smoothed)", display_frame)

    if cv2.waitKey(1) == ord('q'):
        break

webcamera.release()
cv2.destroyAllWindows()
