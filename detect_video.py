from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model(
    source="test_videos/interview.mp4",
    save=True
)

print("Video processed successfully")