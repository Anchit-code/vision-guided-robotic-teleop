import csv
import numpy as np
import matplotlib.pyplot as plt

data = {k: [] for k in [
    "time_s", "target_x", "target_y", "target_z",
    "actual_x", "actual_y", "actual_z", "tracking_error_mm",
    "left_finger_force_N", "right_finger_force_N", "wrist_force_mag_N"
]}

with open("teleop_log.csv", "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        for k in data:
            data[k].append(float(row[k]))

t = np.array(data["time_s"])
err = np.array(data["tracking_error_mm"])
rmse = np.sqrt(np.mean(err ** 2))

fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

# Panel 1: Commanded vs Actual XYZ
axes[0].plot(t, data["target_x"], "r--", label="Target X")
axes[0].plot(t, data["actual_x"], "r-", alpha=0.8, label="Actual X")
axes[0].plot(t, data["target_y"], "g--", label="Target Y")
axes[0].plot(t, data["actual_y"], "g-", alpha=0.8, label="Actual Y")
axes[0].plot(t, data["target_z"], "b--", label="Target Z")
axes[0].plot(t, data["actual_z"], "b-", alpha=0.8, label="Actual Z")
axes[0].set_ylabel("Position (m)")
axes[0].set_title(f"End-Effector Teleoperation Tracking (RMSE: {rmse:.2f} mm)")
axes[0].legend(ncol=3, loc="upper right", fontsize=8)
axes[0].grid(True, alpha=0.3)

# Panel 2: 3D Euclidean Tracking Error
axes[1].plot(t, err, color="purple", linewidth=1.5)
axes[1].axhline(rmse, color="black", linestyle=":", label=f"RMSE = {rmse:.2f} mm")
axes[1].set_ylabel("Tracking Error (mm)")
axes[1].legend(loc="upper right")
axes[1].grid(True, alpha=0.3)

# Panel 3: Force-Torque Sensor Readings
axes[2].plot(t, data["left_finger_force_N"], label="Left Finger Reaction Force (N)")
axes[2].plot(t, data["right_finger_force_N"], label="Right Finger Reaction Force (N)")
axes[2].plot(t, data["wrist_force_mag_N"], alpha=0.7, label="Wrist Joint 7 Force (N)")
axes[2].set_ylabel("Force (N)")
axes[2].set_xlabel("Time (s)")
axes[2].legend(loc="upper right")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("tracking_analysis.png", dpi=200)
print(f"Plot saved to tracking_analysis.png | Overall RMSE: {rmse:.2f} mm")
plt.show()
