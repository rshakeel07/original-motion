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
Kp = np.array([1.0, 1.0, 1.0])  # Proportional gains for xyz
Kd = np.array([0.1, 0.1, 0.1])  # Derivative gains (optional)

# === Safety Limits ===
MAX_VELOCITY = np.array([0.01, 0.01, 0.01])      # m/s per axis
MAX_ACCELERATION = np.array([0.5, 0.5, 0.5])  # m/s² per axis

# === Position Bounds (xyz) ===
POSITION_LIMITS = {
    'x_min': -1, 'x_max': 1,
    'y_min': -1, 'y_max': 1, 
    'z_min': -1, 'z_max': 1
}

# === Communication Settings ===
FEEDBACK_BYTES = 296  # 37 doubles (matches your existing system)
COMMAND_BYTES = 48   # 6 doubles for xdot command
TIMEOUT_SECONDS = 0.5

# === Logging ===
LOG_ENABLED = True
LOG_DIR = "logs"
LOG_FILENAME_FORMAT = "run_{timestamp}.csv"