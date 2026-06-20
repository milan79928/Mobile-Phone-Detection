from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

# Detect objects in image
results = model("test_images/phone5.jpg", save=True)

phone_detected = False
confidence = 0

for r in results:
    for box in r.boxes:

        cls = int(box.cls[0])
        conf = float(box.conf[0])

        label = model.names[cls]

        if label == "cell phone":
            phone_detected = True
            confidence = max(confidence, conf)

print({
    "phone_detected": phone_detected,
    "confidence": round(confidence, 2)
})