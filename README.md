# Vision-Guided 7-DoF Robotic Arm Teleoperation & Force-Torque Telemetry

A real-time, hardware-free robotic manipulation digital twin that maps monocular webcam hand tracking (**MediaPipe Tasks Vision**) to a 7-DoF **Franka Panda** manipulator inside a rigid-body physics simulation (**PyBullet**)(span)(end_span).

Unlike basic kinematic animations, this system solves 3D Damped Least Squares Inverse Kinematics (IK) in real time(span)(end_span), simulates Coulomb contact friction for pick-and-place object stacking(span)(end_span), filters hand-tracking jitter via Exponential Moving Average (EMA) conditioning, and logs 6-DoF joint force-torque telemetry alongside Cartesian tracking error(span)(end_span).

## System Architecture

```mermaid
flowchart LR
    A[Webcam RGB Stream<br/>OpenCV] --> B[Hand Landmarker<br/>21 3D Keypoints]
    B --> C[Spatial Mapping<br/>X/Y, Palm-Scale Depth Z, Pinch]
    C --> D[EMA Low-Pass Filter<br/>alpha = 0.22]
    D --> E[Damped Least Squares IK<br/>PyBullet Solver]
    E --> F[PD Joint Motor Control<br/>7 Arm + 2 Gripper Joints]
    F --> G[Rigid-Body Physics<br/>Gravity & Friction Contact]
    G --> H[Telemetry Logger<br/>Link State & Force-Torque CSV]
