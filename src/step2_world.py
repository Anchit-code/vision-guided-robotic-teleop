import pybullet as p
import pybullet_data
import time

p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.resetDebugVisualizerCamera(1.2, 50, -30, [0.4, 0.0, 0.2])

p.loadURDF("plane.urdf")
p.loadURDF("table/table.urdf", basePosition=[0.5, 0.0, -0.625])
p.loadURDF("cube_small.urdf", basePosition=[0.5, 0.0, 0.025])
robot_id = p.loadURDF("franka_panda/panda.urdf", basePosition=[0, 0, 0], useFixedBase=True)

print("Loaded Franka Panda with joints:", p.getNumJoints(robot_id))
while p.isConnected():
    p.stepSimulation()
    time.sleep(1.0 / 240.0)
