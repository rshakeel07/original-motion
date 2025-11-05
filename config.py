"""
Configuration file for KUKA motion control system.
Centralized parameters for easy tuning and safety management.
"""

import numpy as np

# === Network Configuration ===
KUKA_HOST = 'localhost'  # Replace with KUKA IP
KUKA_PORT = 18882        # TCP port for sending xdot commands
FEEDBACK_PORT = 18882    # TCP port for receiving feedback

# === Control Parameters ===
CONTROL_FREQUENCY = 100  # Hz
DT = 1.0 / CONTROL_FREQUENCY

# === Controller Gains ===
Kp = np.array([2.0, 2.0, 2.0])  # Proportional gains for xyz (increased for faster response)
Kd = np.array([0.1, 0.1, 0.1])  # Derivative gains (optional)

# === Command Smoothing ===
COMMAND_FILTER_ALPHA = 0.3      # Smoothing factor (0.1 = very smooth, 0.9 = less smooth)
MAX_ACCELERATION_CHANGE = 0.05   # Maximum change in command per step (m/s²)

# === Safety Limits ===
# DESIRED limits: Used by trajectory planner for smooth path generation (conservative)
DESIRED_MAX_VELOCITY = np.array([0.05, 0.05, 0.05])      # m/s per axis (5 cm/s - very smooth)
DESIRED_MAX_ACCELERATION = np.array([0.2, 0.2, 0.2])     # m/s² per axis (very smooth)

# ACTUAL limits: Used by controller for execution (more aggressive)
MAX_VELOCITY = np.array([0.2, 0.2, 0.2])      # m/s per axis (15 cm/s - realistic for KUKA)
MAX_ACCELERATION = np.array([1.0, 1.0, 1.0])     # m/s² per axis (increased for faster acceleration)

# === Trajectory Constraints ===
# These parameters control the desired trajectory generation, separate from control limits
TRAJECTORY_MAX_VELOCITY = 0.15      # Maximum velocity for desired trajectory (m/s)
TRAJECTORY_MAX_ACCELERATION = 0.01   # Maximum acceleration for desired trajectory (m/s²)
TRAJECTORY_SMOOTHNESS_FACTOR = 0.8  # Smoothness factor for trajectory generation (0.0 = rough, 1.0 = smooth)

# === Orientation Limits ===
# Angular velocity limits (rad/s)
# DESIRED limits: Used by trajectory planner (conservative)
DESIRED_MAX_ANGULAR_VELOCITY = np.array([0.2, 0.2, 0.2])      # rad/s per axis (≈11.5°/s - very smooth)
DESIRED_MAX_ANGULAR_ACCELERATION = np.array([0.5, 0.5, 0.5])  # rad/s² per axis (very smooth)

# ACTUAL limits: Used by controller (more aggressive)
MAX_ANGULAR_VELOCITY = np.array([0.5, 0.5, 0.5])      # rad/s per axis (≈28.6°/s)
MAX_ANGULAR_ACCELERATION = np.array([2.0, 2.0, 2.0])  # rad/s² per axis

# Orientation limits from neutral position (±20 degrees = ±0.349 radians)
NEUTRAL_ORIENTATION = np.array([np.pi, 0.0, np.pi])  # rx=π, ry=0, rz=π (pointing down, processed)
ORIENTATION_LIMITS = {
    'rx_min': np.pi - 0.349, 'rx_max': np.pi + 0.349,  # ±20° from neutral
    'ry_min': -0.349, 'ry_max': 0.349,                  # ±20° from neutral
    'rz_min': np.pi - 0.349, 'rz_max': np.pi + 0.349   # ±20° from neutral (processed)
}

# === Position Bounds (xyz) ===
# New movement limits for focused workspace
# X range: 0.3 to 0.5 (200mm range)
# Y range: -0.1 to 0.1 (200mm range) 
# Z range: 0.33 to 0.53 (200mm range)
POSITION_LIMITS = {
    # 'x_min': 0.45, 'x_max': 0.5,      # X bounds: 300mm to 500mm
    # 'y_min': -0.05, 'y_max': 0.05,     # Y bounds: -100mm to 100mm
    # 'z_min': 0.1, 'z_max': 0.25     # Z bounds: 330mm to 530mm
    'x_min': 0.3, 'x_max': 0.48,      # X bounds: 300mm to 500mm
    'y_min': -0.09, 'y_max': 0.09,     # Y bounds: -100mm to 100mm
    'z_min': 0.33, 'z_max': 0.51     # Z bounds: 330mm to 530mm
}

# === Home Position ===
# Centered in the new focused workspace
HOME_POSITION = [0.45, 0.0, 0.43]  # [x, y, z] in meters - center of new bounds

# === Safety Padding ===
SAFETY_PADDING = 0.02  # 2cm padding from workspace boundaries

# === Communication Settings ===
FEEDBACK_BYTES = 296  # 37 doubles (matches your existing system)
COMMAND_BYTES = 48   # 6 doubles for xdot command
TIMEOUT_SECONDS = 0.5

# === Logging ===
LOG_ENABLED = True
LOG_DIR = "logs"
LOG_FILENAME_FORMAT = "run_{timestamp}.csv"