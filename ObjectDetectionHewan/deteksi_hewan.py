import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

HEWAN = [
    "cat", "dog", "bird", "cow", "sheep",
    "horse", "elephant", "bear", "zebra", "giraffe"
]

# 🔁 Terjemahan ke Bahasa Indonesia
TERJEMAHAN = {
    "cat": "kucing",
    "dog": "anjing",
    "bird": "burung",
    "cow": "sapi",
    "sheep": "domba",
    "horse": "kuda",
    "elephant": "gajah",
    "bear": "beruang",
    "zebra": "zebra",
    "giraffe": "jerapah"
}

def generate_frames():
    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()
        if not success:
            break

        results = model(frame)

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = model.names[cls]

                if label not in HEWAN:
                    continue

                # 🔁 ubah ke bahasa Indonesia
                label_id = TERJEMAHAN.get(label, label)

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    label_id,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2,
                )

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n'
        )

    cap.release()