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
MAX_VELOCITY = np.array([0.15, 0.15, 0.15])      # m/s per axis (15 cm/s - realistic for KUKA)
MAX_ACCELERATION = np.array([1.0, 1.0, 1.0])     # m/s² per axis (increased for faster acceleration)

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
# Robot movement capabilities:
# Corner 1: [0.26926939, 0.24323071, 0.50762086]
# Corner 2: [0.42740668, -0.23930933, 0.36999853]
# Safety margin: 0.02m inward from each boundary
POSITION_LIMITS = {
    'x_min': 0.26926939 + 0.02, 'x_max': 0.42740668 - 0.02,  # X bounds with safety margin
    'y_min': -0.23930933 + 0.02, 'y_max': 0.24323071 - 0.02,  # Y bounds with safety margin
    'z_min': 0.36999853 + 0.02, 'z_max': 0.50762086 - 0.02    # Z bounds with safety margin
}

# === Home Position ===
# Centered in the new safe workspace
HOME_POSITION = [0.348338035, 0.00196069, 0.438809695]  # [x, y, z] in meters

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