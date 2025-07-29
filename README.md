# KUKA Motion Control System

A modular Python-based motion control system for 6DOF KUKA robots. Replaces hand controller functionality with trajectory planning and closed-loop control.

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Trajectory    │───▶│   Controller    │───▶│   KUKA Arm      │
│   Generator     │    │   (Safety)      │    │   (Hardware)    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Visualizer    │    │   Logger        │    │   Feedback      │
│   (Optional)    │    │   (Data)        │    │   (Position)    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 🚀 Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Test Connection

```bash
python main.py --test-connection
```

### Run with Mock Interface (Safe Testing)

```bash
python main.py --mock --trajectory circle --radius 0.05
```

### Run with Real KUKA

```bash
python main.py --trajectory circle --radius 0.1 --duration 10
```

## 📁 Project Structure

```
kuka_motion/
├── main.py                 # Entry point
├── config.py              # Central configuration
├── requirements.txt        # Dependencies
├── README.md              # This file
├── core/                  # Core logic (hardware-agnostic)
│   ├── trajectory.py      # Trajectory generation & splines
│   └── controller.py      # Closed-loop control & safety
├── interface/             # Hardware communication
│   └── kuka_interface.py  # KUKA TCP communication
├── utils/                 # Utilities
│   └── logger.py          # Data logging & visualization
└── logs/                  # Execution logs (auto-created)
```

## 🎯 Features

### ✅ Safety Features
- **Position bounds checking** - Stops if robot goes out of safe zone
- **Velocity limiting** - Prevents excessive speeds
- **Acceleration limiting** - Smooth motion control
- **Emergency stop** - Ctrl+C immediately stops motion
- **Connection monitoring** - Detects communication failures

### 📊 Trajectory Types
- **Line** - Straight line between two points
- **Circle** - Circular motion with configurable radius
- **Square** - Square pattern with configurable size

### 🔧 Control Features
- **Closed-loop control** - Uses position feedback for accuracy
- **Spline interpolation** - Smooth, differentiable trajectories
- **Real-time visualization** - Optional 3D plotting
- **Data logging** - CSV export for analysis

## ⚙️ Configuration

Edit `config.py` to adjust:

```python
# Safety limits
MAX_VELOCITY = np.array([0.1, 0.1, 0.1])      # m/s per axis
MAX_ACCELERATION = np.array([0.5, 0.5, 0.5])  # m/s² per axis

# Position bounds
POSITION_LIMITS = {
    'x_min': -0.5, 'x_max': 0.5,
    'y_min': -0.5, 'y_max': 0.5, 
    'z_min': 0.1, 'z_max': 0.8
}

# Controller gains
Kp = np.array([1.0, 1.0, 1.0])  # Proportional gains
Kd = np.array([0.1, 0.1, 0.1])  # Derivative gains
```

## 🎮 Usage Examples

### Basic Circle Motion
```bash
python main.py --trajectory circle --radius 0.1 --duration 10
```

### Custom Line Motion
```bash
python main.py --trajectory line \
    --start-pos 0.0 0.0 0.3 \
    --end-pos 0.2 0.1 0.3 \
    --duration 5
```

### Square Pattern
```bash
python main.py --trajectory square \
    --center 0.0 0.0 0.3 \
    --side-length 0.15 \
    --duration 12
```

### Testing Without Hardware
```bash
python main.py --mock --trajectory circle --no-plotting
```

## 🔌 KUKA Communication

The system communicates with KUKA via TCP:

- **Command Port**: Sends xdot commands `[vx, vy, vz, ωx, ωy, ωz]`
- **Feedback Port**: Receives position/velocity feedback
- **Data Format**: Little-endian doubles (6 doubles = 48 bytes)

### Network Configuration
```python
KUKA_HOST = 'localhost'  # Replace with KUKA IP
KUKA_PORT = 3000         # Command port
FEEDBACK_PORT = 3001     # Feedback port
```

## 🛡️ Safety Guidelines

### Before Running
1. **Test connection** - Use `--test-connection` flag
2. **Verify bounds** - Check `POSITION_LIMITS` in config
3. **Start small** - Use small radius/duration for first tests
4. **Use mock mode** - Test trajectories with `--mock` first

### During Operation
1. **Monitor position** - Watch for out-of-bounds warnings
2. **Keep emergency stop ready** - Ctrl+C stops immediately
3. **Check logs** - Review CSV files for analysis

### Emergency Procedures
- **Immediate stop**: Ctrl+C
- **Hardware stop**: Use KUKA emergency stop button
- **Communication loss**: System will stop automatically

## 📈 Data Analysis

Logs are saved to `logs/` directory with format:
```
trajectory_YYYY-MM-DD_HH-MM-SS.csv
```

Columns include:
- Timestamp and elapsed time
- Desired vs actual position
- Position error
- Command velocities

## 🔧 Development

### Adding New Trajectories
1. Add method to `TrajectoryGenerator` class
2. Add case in `create_trajectory()` function
3. Add command line argument if needed

### Extending Safety Features
1. Modify `SafetyLimiter` class in `controller.py`
2. Add new checks to `check_position_bounds()`
3. Update configuration parameters

### Custom Controllers
1. Inherit from `Controller` class
2. Override `compute_command()` method
3. Add new controller type to main script

## 🐛 Troubleshooting

### Connection Issues
- Check KUKA IP address in `config.py`
- Verify ports are not blocked by firewall
- Test with `--test-connection` flag

### Motion Issues
- Reduce velocity limits for smoother motion
- Adjust controller gains (`Kp`, `Kd`)
- Check position bounds are appropriate

### Performance Issues
- Reduce control frequency in `config.py`
- Disable plotting with `--no-plotting`
- Disable logging with `--no-logging`

## 📝 License

This project is for educational and research purposes. Use with appropriate safety measures when working with industrial robots.

## ⚠️ Disclaimer

This software controls industrial robots. Always:
- Test thoroughly before use
- Have emergency procedures ready
- Follow all safety guidelines
- Use appropriate personal protective equipment
