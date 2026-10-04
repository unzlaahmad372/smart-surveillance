import cv2, time
from src.detection.detector import Detector

d = Detector()
d.load_model()

# Try camera first, fall back to blank frame
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
cap.release()
if not ret:
    import numpy as np
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    print("Camera busy — using blank frame")

print(f"Frame shape: {frame.shape}")

for label, fn in [("person", d._detect_person), ("fire", d._detect_fire), ("weapon", d._detect_weapon)]:
    fn(frame)  # warmup
    t = time.perf_counter()
    for _ in range(5):
        fn(frame)
    ms = (time.perf_counter() - t) / 5 * 1000
    print(f"{label:8s}: {ms:.0f} ms/frame")

# Total
d.detect(frame)  # warmup
t = time.perf_counter()
for _ in range(5):
    d.detect(frame)
ms = (time.perf_counter() - t) / 5 * 1000
print(f"{'TOTAL':8s}: {ms:.0f} ms/frame  =>  ~{1000/ms:.1f} FPS max")
