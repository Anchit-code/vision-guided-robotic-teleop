import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
detector = vision.HandLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = detector.detect(mp_image)

    if result.hand_landmarks:
        lm = result.hand_landmarks[0]
        h, w, _ = frame.shape
        for pt in lm:
            cv2.circle(frame, (int(pt.x * w), int(pt.y * h)), 4, (0, 255, 0), -1)

        palm_scale = np.linalg.norm(np.array([lm[0].x, lm[0].y]) - np.array([lm[9].x, lm[9].y]))
        pinch_dist = np.linalg.norm(np.array([lm[4].x, lm[4].y]) - np.array([lm[8].x, lm[8].y]))

        rob_x = np.clip(np.interp(palm_scale, [0.10, 0.28], [0.30, 0.70]), 0.30, 0.70)
        rob_y = np.clip(np.interp(lm[9].x, [0.15, 0.85], [-0.35, 0.35]), -0.35, 0.35)
        rob_z = np.clip(np.interp(lm[9].y, [0.15, 0.85], [0.50, 0.03]), 0.03, 0.50)
        grip = np.clip(np.interp(pinch_dist, [0.03, 0.13], [0.0, 0.04]), 0.0, 0.04)

        cv2.putText(frame, f"XYZ: ({rob_x:.2f},{rob_y:.2f},{rob_z:.2f}) Grip:{grip:.3f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

    cv2.imshow("Step 3: Hand Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
