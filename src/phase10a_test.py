# src/phase10a_test.py
import os
import cv2
from inference import predict_path

r = predict_path(os.path.join("dataset", "NEU-CLS", "Sc_1.bmp"),
                 with_gradcam=True)
print("Class      :", r["class_name"])
print("Confidence :", f"{r['confidence']*100:.2f}%")
print("Decision   :", r["decision"])
print("Time (ms)  :", r["time_ms"], "(includes file preprocessing; first call is slow)")
cv2.imwrite(os.path.join("outputs", "phase10a_gradcam_test.png"),
            cv2.cvtColor(r["overlay"], cv2.COLOR_RGB2BGR))
print("Saved outputs/phase10a_gradcam_test.png")