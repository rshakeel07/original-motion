"""
Configuration file for the Standalone KUKA Motion Controller.
Easy-to-modify settings for customization and deployment.
"""

# === Network Configuration ===
COMMAND_PORT = 5000          # TCP port for receiving commands
KUKA_HOST = 'localhost'      # KUKA robot IP address (change this!)
KUKA_PORT = 18882           # KUKA robot TCP port

# === Safety Configuration ===
HEARTBEAT_TIMEOUT = 2.0     # Command timeout in seconds
MAX_COMMAND_AGE = 1.0       # Maximum age of commands in seconds

# Movement limits per command
MIN_POSITION_CHANGE = 0.001  # Minimum movement threshold (1mm)
MAX_POSITION_CHANGE = 0.2    # Maximum movement per command (20cm)

# === Control Configuration ===
CONTROL_FREQUENCY = 100      # Control loop frequency (Hz)
ENABLE_ORIENTATION_CONTROL = True  # Enable orientation control

# === Logging Configuration ===
LOG_LEVEL = 'INFO'           # DEBUG, INFO, WARNING, ERROR
LOG_TO_FILE = True           # Save logs to file
LOG_DIR = 'logs'             # Log directory

# === Security Configuration ===
ALLOW_REMOTE_CONNECTIONS = False  # Only allow localhost connections
MAX_CLIENTS = 5              # Maximum simultaneous client connections
CLIENT_TIMEOUT = 5.0         # Client connection timeout (seconds)

# === Emergency Configuration ===
EMERGENCY_STOP_ON_ERROR = True    # Emergency stop on any error
EMERGENCY_STOP_ON_TIMEOUT = True  # Emergency stop on command timeout

# === Performance Configuration ===
BUFFER_SIZE = 1024           # TCP buffer size
SOCKET_TIMEOUT = 1.0         # Socket timeout for non-blocking operations

# === Validation Configuration ===
VALIDATE_POSITION = True     # Validate position bounds
VALIDATE_ORIENTATION = True  # Validate orientation bounds
VALIDATE_MOVEMENT = True     # Validate movement distance

# === Debug Configuration ===
DEBUG_MODE = False           # Enable debug output
VERBOSE_LOGGING = False      # Enable verbose logging
SAVE_COMMAND_HISTORY = True  # Save command history for debugging

# === Custom Safety Limits (override config.py if needed) ===
# Uncomment and modify these to override the main config.py limits
# CUSTOM_POSITION_LIMITS = {
#     'x_min': 0.3, 'x_max': 0.48,
#     'y_min': -0.09, 'y_max': 0.09,
#     'z_min': 0.33, 'z_max': 0.51
# }
# 
# CUSTOM_ORIENTATION_LIMITS = {
#     'rx_min': 2.792, 'rx_max': 3.491,
#     'ry_min': -0.349, 'ry_max': 0.349,
#     'rz_min': 2.792, 'rz_max': 3.491
# }

# === Network Interface Configuration ===
# Set to '0.0.0.0' to accept connections from any IP
# Set to '127.0.0.1' to only accept local connections
BIND_ADDRESS = '0.0.0.0'    # Network interface to bind to

# === Advanced Configuration ===
# PID Controller gains (override if needed)
# CUSTOM_PID_GAINS = {
#     'position': {'kp': [0.5, 0.5, 0.5], 'ki': [0.01, 0.01, 0.01], 'kd': [0.1, 0.1, 0.1]},
#     'orientation': {'kp': [0.3, 0.3, 0.3], 'ki': [0.01, 0.01, 0.01], 'kd': [0.05, 0.05, 0.05]}
# }

# === Health Check Configuration ===
HEALTH_CHECK_INTERVAL = 1.0  # Health check frequency (seconds)
ENABLE_HEALTH_CHECKS = True  # Enable health monitoring

# === Backup Configuration ===
SAVE_CONFIG_BACKUP = True    # Save configuration backup on startup
CONFIG_BACKUP_DIR = 'backups'  # Configuration backup directory

# === Example Customization ===
"""
To customize the controller for your specific use case:

1. Change KUKA connection settings:
   KUKA_HOST = '192.168.1.100'  # Your KUKA IP
   KUKA_PORT = 18882            # Your KUKA port

2. Adjust safety limits:
   MAX_POSITION_CHANGE = 0.05   # 5cm max movement
   HEARTBEAT_TIMEOUT = 5.0      # 5 second timeout

3. Enable remote connections:
   ALLOW_REMOTE_CONNECTIONS = True
   BIND_ADDRESS = '0.0.0.0'

4. Customize logging:
   LOG_LEVEL = 'DEBUG'
   VERBOSE_LOGGING = True

5. Adjust control parameters:
   CONTROL_FREQUENCY = 50       # 50 Hz control loop
   ENABLE_ORIENTATION_CONTROL = False  # Disable orientation control
"""


