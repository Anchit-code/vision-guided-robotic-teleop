import csv
import time
import cv2
import numpy as np
import pybullet as p
import pybullet_data
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. Initialize PyBullet Physics World
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.resetDebugVisualizerCamera(1.15, 50, -32, [0.45, 0.0, 0.15])

p.loadURDF("plane.urdf")
p.loadURDF("table/table.urdf", basePosition=[0.5, 0.0, -0.625])

cube1 = p.loadURDF("cube_small.urdf", basePosition=[0.5, -0.1, 0.025])
cube2 = p.loadURDF("cube_small.urdf", basePosition=[0.5, 0.1, 0.025])
p.changeVisualShape(cube2, -1, rgbaColor=[0.1, 0.5, 0.9, 1.0])

for c in [cube1, cube2]:
    p.changeDynamics(c, -1, lateralFriction=2.0, spinningFriction=0.1, rollingFriction=0.01)

robot_id = p.loadURDF("franka_panda/panda.urdf", basePosition=[0, 0, 0], useFixedBase=True)

ARM_JOINTS = list(range(7))
FINGER_JOINTS = [9, 10]
END_EFFECTOR_LINK = 11

# Enable force-torque sensors on all arm joints and gripper fingers
for j in ARM_JOINTS + FINGER_JOINTS:
    p.enableJointForceTorqueSensor(robot_id, j, enableSensor=1)

for f_idx in FINGER_JOINTS:
    p.changeDynamics(robot_id, f_idx, lateralFriction=2.0)

down_orn = p.getQuaternionFromEuler([np.pi, 0, 0])

# 2. Initialize MediaPipe Hand Landmarker
base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
detector = vision.HandLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)

# 3. Initialize CSV Trajectory & Force-Torque Logger
log_file = open("teleop_log.csv", "w", newline="")
writer = csv.writer(log_file)
writer.writerow([
    "time_s",
    "target_x", "target_y", "target_z",
    "actual_x", "actual_y", "actual_z",
    "tracking_error_mm",
    "gripper_cmd_m",
    "left_finger_force_N", "right_finger_force_N",
    "wrist_force_mag_N", "max_arm_torque_Nm"
])

smooth_pos = np.array([0.5, 0.0, 0.30])
smooth_grip = 0.04
ALPHA = 0.22
line_id = -1
t0 = time.time()

try:
    while cap.isOpened() and p.isConnected():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = detector.detect(mp_image)

        target_pos = smooth_pos.copy()
        target_grip = smooth_grip

        if result.hand_landmarks:
            lm = result.hand_landmarks[0]
            h, w, _ = frame.shape
            for pt in lm:
                cv2.circle(frame, (int(pt.x * w), int(pt.y * h)), 3, (0, 255, 0), -1)

            palm_scale = np.linalg.norm(np.array([lm[0].x, lm[0].y]) - np.array([lm[9].x, lm[9].y]))
            pinch_dist = np.linalg.norm(np.array([lm[4].x, lm[4].y]) - np.array([lm[8].x, lm[8].y]))

            rob_x = np.clip(np.interp(palm_scale, [0.10, 0.28], [0.30, 0.70]), 0.30, 0.70)
            rob_y = np.clip(np.interp(lm[9].x, [0.15, 0.85], [-0.35, 0.35]), -0.35, 0.35)
            rob_z = np.clip(np.interp(lm[9].y, [0.15, 0.85], [0.50, 0.025]), 0.025, 0.50)

            target_pos = np.array([rob_x, rob_y, rob_z])
            target_grip = np.clip(np.interp(pinch_dist, [0.03, 0.13], [0.0, 0.04]), 0.0, 0.04)

        smooth_pos = (1.0 - ALPHA) * smooth_pos + ALPHA * target_pos
        smooth_grip = (1.0 - ALPHA) * smooth_grip + ALPHA * target_grip

        joint_angles = p.calculateInverseKinematics(robot_id, END_EFFECTOR_LINK, smooth_pos, down_orn)
        for i in ARM_JOINTS:
            p.setJointMotorControl2(robot_id, i, p.POSITION_CONTROL, targetPosition=joint_angles[i], force=250)

        for f_idx in FINGER_JOINTS:
            p.setJointMotorControl2(robot_id, f_idx, p.POSITION_CONTROL, targetPosition=smooth_grip, force=60)

        p.stepSimulation()

        # Query actual end-effector world position (index 4 is worldLinkFramePosition)
        link_state = p.getLinkState(robot_id, END_EFFECTOR_LINK, computeForwardKinematics=1)
        actual_pos = np.array(link_state[4])
        tracking_error_mm = np.linalg.norm(smooth_pos - actual_pos) * 1000.0

        # Query force-torque reaction vectors [Fx, Fy, Fz, Mx, My, Mz] and motor torques
        arm_states = p.getJointStates(robot_id, ARM_JOINTS)
        finger_states = p.getJointStates(robot_id, FINGER_JOINTS)

        left_finger_force = np.linalg.norm(finger_states[0][2][:3])
        right_finger_force = np.linalg.norm(finger_states[1][2][:3])
        wrist_force_mag = np.linalg.norm(arm_states[6][2][:3])
        max_arm_torque = max(abs(s[3]) for s in arm_states)

        elapsed = time.time() - t0
        writer.writerow([
            round(elapsed, 4),
            round(smooth_pos[0], 5), round(smooth_pos[1], 5), round(smooth_pos[2], 5),
            round(actual_pos[0], 5), round(actual_pos[1], 5), round(actual_pos[2], 5),
            round(tracking_error_mm, 3),
            round(smooth_grip, 5),
            round(left_finger_force, 3), round(right_finger_force, 3),
            round(wrist_force_mag, 3), round(max_arm_torque, 3)
        ])

        line_id = p.addUserDebugLine(
            lineFromXYZ=[smooth_pos[0], smooth_pos[1], smooth_pos[2]],
            lineToXYZ=[smooth_pos[0], smooth_pos[1], 0.0],
            lineColorRGB=[1, 0, 0],
            lineWidth=2,
            replaceItemUniqueId=line_id
        )

        cv2.putText(frame, f"Err: {tracking_error_mm:.1f}mm | GripF: {left_finger_force:.1f}N",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        cv2.imshow("Hand Teleoperation (Logged)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        time.sleep(1.0 / 60.0)
finally:
    log_file.close()
    cap.release()
    cv2.destroyAllWindows()
    p.disconnect()
    print("Saved telemetry to teleop_log.csv")
