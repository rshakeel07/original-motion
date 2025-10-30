# Standalone KUKA Motion Controller

A secure, safe, and standalone interface for controlling KUKA robots via TCP commands. This controller provides comprehensive safety features, real-time monitoring, and a simple JSON-based command interface.

## 🚀 Features

- **TCP Server Interface**: Receive commands over network connections
- **Comprehensive Safety**: Multiple layers of safety validation and limits
- **Real-time Control**: High-frequency control loop with PID controllers
- **Emergency Stop**: Immediate stop capability for safety
- **Command Validation**: All commands are validated before execution
- **Heartbeat Monitoring**: Automatic timeout for stale commands
- **Logging & Monitoring**: Detailed logging of all operations
- **Multi-client Support**: Handle multiple client connections
- **Graceful Shutdown**: Safe cleanup on exit

## 🛡️ Safety Features

### Position Limits
- **X-axis**: 0.3m to 0.48m (300mm to 480mm)
- **Y-axis**: -0.09m to 0.09m (-90mm to 90mm)  
- **Z-axis**: 0.33m to 0.51m (330mm to 510mm)

### Movement Limits
- **Maximum velocity**: 20 cm/s per axis
- **Maximum acceleration**: 1.0 m/s² per axis
- **Maximum movement per command**: 10cm
- **Minimum movement threshold**: 1mm

### Orientation Limits
- **RX (Roll)**: ±20° from neutral (π ± 0.349 rad)
- **RY (Pitch)**: ±20° from neutral (±0.349 rad)
- **RZ (Yaw)**: ±20° from neutral (π ± 0.349 rad)

### Automatic Safety
- **Command timeout**: 2 seconds (stops movement if no new commands)
- **Error handling**: Emergency stop on any error
- **Boundary checking**: All positions validated before execution
- **Velocity limiting**: Commands automatically clamped to safe limits

## 📋 Requirements

- Python 3.7+
- KUKA robot with TCP interface
- Network connectivity
- Required Python packages (see `requirements.txt`)

## 🔧 Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd kuka_motion
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure KUKA connection**:
   Edit `config.py` to set your KUKA robot's IP address and port:
   ```python
   KUKA_HOST = '192.168.1.100'  # Your KUKA IP address
   KUKA_PORT = 18882            # Your KUKA port
   ```

## 🚀 Usage

### Starting the Controller

1. **Basic startup**:
   ```bash
   python standalone_controller.py
   ```

2. **Custom port**:
   ```bash
   python standalone_controller.py 5001
   ```

3. **The controller will**:
   - Connect to the KUKA robot
   - Start TCP server on specified port
   - Initialize safety systems
   - Wait for commands

### Command Interface

The controller accepts JSON commands over TCP. All commands must include a `type` field.

#### Move Command
```json
{
  "type": "move",
  "position": [0.4, 0.0, 0.43],
  "orientation": [3.14159, 0.0, 3.14159]
}
```

- `position`: [x, y, z] in meters (optional)
- `orientation`: [rx, ry, rz] in radians (optional)
- At least one must be specified

#### Stop Command
```json
{
  "type": "stop"
}
```

#### Status Command
```json
{
  "type": "status"
}
```

#### Emergency Stop
```json
{
  "type": "emergency_stop"
}
```

### Response Format

All commands return a JSON response:

```json
{
  "status": "success|error",
  "message": "Description of what happened",
  "data": "Additional data if applicable"
}
```

## 🧪 Testing

### Using the Test Client

1. **Start the controller** in one terminal:
   ```bash
   python standalone_controller.py
   ```

2. **Run the test client** in another terminal:
   ```bash
   python test_client.py
   ```

3. **The test client will**:
   - Connect to the controller
   - Run movement demonstrations
   - Test safety validation
   - Provide interactive mode

### Interactive Commands

In the test client interactive mode:

```
> status                    # Get current status
> move 0.4 0.0 0.43       # Move to position
> move 0.4 0.0 0.43 3.14 0 3.14  # Move with orientation
> stop                     # Stop movement
> emergency                # Emergency stop
> quit                     # Exit
```

## 🔌 Network Protocol

### TCP Connection
- **Default port**: 5000
- **Protocol**: JSON over TCP
- **Encoding**: UTF-8
- **Connection**: Persistent (keep-alive)

### Message Format
- **Request**: Single JSON object
- **Response**: Single JSON object
- **No framing**: Messages are delimited by connection state

### Example Session
```bash
# Connect to controller
telnet localhost 5000

# Send move command
{"type": "move", "position": [0.4, 0.0, 0.43]}

# Receive response
{"status": "success", "message": "Command accepted", "target_position": [0.4, 0.0, 0.43]}

# Send status request
{"type": "status"}

# Receive status
{"status": "success", "current_position": [0.4, 0.0, 0.43], ...}
```

## 🛡️ Security Considerations

### Network Security
- **Firewall**: Restrict access to controller port
- **Authentication**: Consider adding authentication layer
- **Encryption**: Use VPN or encrypted tunnel for sensitive environments
- **Access Control**: Limit network access to trusted hosts

### Robot Safety
- **Emergency Stop**: Always accessible physical emergency stop
- **Supervision**: Monitor robot during operation
- **Testing**: Test in safe environment first
- **Backup**: Keep backup of robot programs

## 📊 Monitoring and Logging

### Real-time Monitoring
- **Position tracking**: Current and target positions
- **Movement status**: Active movement or idle
- **Connection status**: KUKA and client connections
- **Error reporting**: Detailed error messages

### Logging
- **Command log**: All received commands
- **Movement log**: Position and orientation changes
- **Error log**: Safety violations and errors
- **Performance log**: Control loop timing

## 🚨 Troubleshooting

### Common Issues

1. **Connection Failed**:
   - Check KUKA IP address in `config.py`
   - Verify network connectivity
   - Check firewall settings

2. **Commands Rejected**:
   - Verify position is within safety limits
   - Check movement distance limits
   - Ensure valid JSON format

3. **Robot Not Moving**:
   - Check emergency stop status
   - Verify KUKA connection
   - Check command timeout

4. **Performance Issues**:
   - Adjust control frequency in `config.py`
   - Check network latency
   - Monitor CPU usage

### Debug Mode

Enable verbose logging by modifying the controller:
```python
# In standalone_controller.py
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 🔧 Configuration

### Key Parameters in `config.py`

```python
# Network settings
KUKA_HOST = 'localhost'      # KUKA robot IP
KUKA_PORT = 18882           # KUKA robot port

# Control parameters
CONTROL_FREQUENCY = 100      # Hz
MAX_VELOCITY = [0.2, 0.2, 0.2]  # m/s per axis

# Safety limits
POSITION_LIMITS = {...}      # Workspace boundaries
ORIENTATION_LIMITS = {...}   # Orientation constraints
```

### Controller Parameters

```python
# In standalone_controller.py
self.heartbeat_timeout = 2.0      # Command timeout (seconds)
self.max_position_change = 0.1    # Maximum movement per command (m)
self.min_position_change = 0.001  # Minimum movement threshold (m)
```

## 📚 API Reference

### StandaloneController Class

#### Methods
- `start()`: Start controller and TCP server
- `stop()`: Stop controller and cleanup
- `_process_command(command)`: Process incoming commands
- `_execute_movement()`: Execute robot movement
- `_validate_position(position)`: Validate position safety
- `_validate_orientation(orientation)`: Validate orientation safety

#### Properties
- `is_running`: Controller running status
- `emergency_stop`: Emergency stop status
- `current_position`: Current robot position
- `target_position`: Target position
- `kuka_connected`: KUKA connection status

## 🤝 Contributing

1. **Fork the repository**
2. **Create feature branch**: `git checkout -b feature-name`
3. **Make changes** and test thoroughly
4. **Submit pull request** with detailed description

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## ⚠️ Disclaimer

This software is provided "as is" without warranty. Robot control involves inherent risks. Always:

- Test in safe environment first
- Have emergency stop accessible
- Supervise robot operation
- Follow all safety procedures
- Comply with local regulations

## 🆘 Support

For issues and questions:
1. Check this README and troubleshooting section
2. Review error logs and messages
3. Test with simple commands first
4. Verify network and KUKA connectivity
5. Contact maintainers with detailed error information

---

**Remember**: Safety first! Always test in a safe environment and have emergency procedures ready.


