#!/usr/bin/env python3
"""
Standalone KUKA Motion Controller
A secure, safe interface for receiving position and orientation commands via TCP
and moving the KUKA arm with comprehensive safety checks.

Features:
- TCP server for receiving commands
- Comprehensive safety validation
- Emergency stop capability
- Logging and monitoring
- Configurable safety limits
- Heartbeat monitoring
"""

import socket
import struct
import json
import time
import threading
import signal
import sys
import numpy as np
from typing import Dict, Any, Optional, Tuple
import config
from interface.kuka_interface import KUKAInterface
from core.controller import PIDController
from utils.logger import DataLogger
from utils.orientation import process_kuka_orientation


class StandaloneController:
    """
    Standalone KUKA motion controller with TCP command interface.
    Provides safe, secure robot control with comprehensive safety checks.
    """
    
    def __init__(self, command_port: int = 5000):
        self.command_port = command_port
        self.server_socket = None
        self.is_running = False
        self.emergency_stop = False
        
        # KUKA interface
        self.kuka = KUKAInterface()
        
        # Controller components
        self.controller = PIDController()
        
        # Safety and monitoring
        self.last_command_time = 0
        self.heartbeat_timeout = 10.0  # seconds (increased from 2.0)
        self.max_command_age = 1.0   # seconds
        
        # Command validation
        self.min_position_change = 0.0001  # 0.1mm minimum movement (reduced from 0.5mm)
        self.max_position_change = 0.2    # 20cm maximum movement per command
        
        # Speed override parameters (multipliers for faster movement)
        self.position_speed_multiplier = 8.0    # 8x faster position movement (increased from 4x)
        self.orientation_speed_multiplier = 6.0  # 6x faster orientation movement (increased from 3x)
        
        # Logging - simplified for standalone use
        self.logger = DataLogger()
        
        # Threading
        self.command_thread = None
        self.monitor_thread = None
        
        # Current state
        self.current_position = None
        self.current_orientation = None
        self.target_position = None
        self.target_orientation = None
        
        # Safety limits from config
        self.position_limits = config.POSITION_LIMITS
        # Override orientation limits to allow ±50 degrees instead of ±20 degrees
        self.orientation_limits = {
            'rx_min': np.pi - 0.873, 'rx_max': np.pi + 0.873,  # ±50° from neutral
            'ry_min': -0.873, 'ry_max': 0.873,                  # ±50° from neutral  
            'rz_min': np.pi - 0.873, 'rz_max': np.pi + 0.873   # ±50° from neutral
        }
        self.max_velocity = config.MAX_VELOCITY
        self.max_angular_velocity = config.MAX_ANGULAR_VELOCITY
        
        print("🚀 Standalone KUKA Controller initialized")
        print(f"   Command port: {self.command_port}")
        print(f"   Safety limits: {self.position_limits}")
        print(f"   Orientation limits: ±50° from neutral (overridden)")
        print(f"   Speed multipliers: Position {self.position_speed_multiplier}x, Orientation {self.orientation_speed_multiplier}x")
        print(f"   Ultra-sharp movements: 0.1mm precision, 0.1° orientation precision")
        print(f"   Max velocity: {self.max_velocity}")
    
    def start(self):
        """Start the controller and TCP server."""
        try:
            # Connect to KUKA
            if not self.kuka.connect():
                print("❌ Failed to connect to KUKA. Exiting.")
                return False
            
            # Get initial position
            self._update_current_state()
            if self.current_position is None:
                print("❌ Failed to get initial position from KUKA. Exiting.")
                return False
            
            # Start TCP server
            self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.server_socket.bind(('0.0.0.0', self.command_port))
            self.server_socket.listen(5)
            self.server_socket.settimeout(1.0)
            
            print(f"✅ TCP server started on port {self.command_port}")
            print(f"📍 Current position: {self.current_position}")
            print(f"🎯 Ready to receive commands")
            
            # Start monitoring thread
            self.is_running = True
            self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
            self.monitor_thread.start()
            
            # Main command loop
            self._command_loop()
            
        except Exception as e:
            print(f"❌ Error starting controller: {e}")
            return False
        
        return True
    
    def stop(self):
        """Stop the controller and cleanup."""
        print("🛑 Stopping controller...")
        self.is_running = False
        self.emergency_stop = True
        
        # Stop KUKA movement
        if self.kuka.is_connected:
            self.kuka.send_command(np.zeros(6))
        
        # Close sockets
        if self.server_socket:
            self.server_socket.close()
        
        # Disconnect from KUKA
        self.kuka.disconnect()
        
        print("✅ Controller stopped")
    
    def _command_loop(self):
        """Main loop for handling TCP commands."""
        while self.is_running and not self.emergency_stop:
            try:
                # Accept connections
                client_socket, addr = self.server_socket.accept()
                print(f"🔌 New connection from {addr}")
                
                # Handle client in separate thread
                client_thread = threading.Thread(
                    target=self._handle_client, 
                    args=(client_socket, addr),
                    daemon=True
                )
                client_thread.start()
                
            except socket.timeout:
                continue
            except Exception as e:
                if self.is_running:
                    print(f"⚠️ Error in command loop: {e}")
    
    def _handle_client(self, client_socket: socket.socket, addr: Tuple[str, int]):
        """Handle individual client connection."""
        try:
            # Set a longer timeout for interactive clients
            client_socket.settimeout(30.0)  # 30 seconds instead of 5
            
            while self.is_running and not self.emergency_stop:
                # Receive command
                data = client_socket.recv(1024)
                if not data:
                    break
                
                try:
                    command = json.loads(data.decode('utf-8'))
                    response = self._process_command(command)
                    client_socket.send(json.dumps(response).encode('utf-8'))
                    
                except json.JSONDecodeError:
                    response = {"status": "error", "message": "Invalid JSON"}
                    client_socket.send(json.dumps(response).encode('utf-8'))
                
        except socket.timeout:
            print(f"⏰ Client {addr} timed out (no commands received)")
        except Exception as e:
            print(f"⚠️ Error handling client {addr}: {e}")
        finally:
            client_socket.close()
            print(f"🔌 Client {addr} disconnected")
    
    def _process_command(self, command: Dict[str, Any]) -> Dict[str, Any]:
        """Process and validate incoming command."""
        try:
            command_type = command.get('type', 'unknown')
            
            if command_type == 'move':
                return self._handle_move_command(command)
            elif command_type == 'stop':
                return self._handle_stop_command(command)
            elif command_type == 'status':
                return self._handle_status_command(command)
            elif command_type == 'emergency_stop':
                return self._handle_emergency_stop_command(command)
            else:
                return {"status": "error", "message": f"Unknown command type: {command_type}"}
                
        except Exception as e:
            return {"status": "error", "message": f"Command processing error: {str(e)}"}
    
    def _handle_move_command(self, command: Dict[str, Any]) -> Dict[str, Any]:
        """Handle move command with comprehensive safety checks."""
        try:
            # Extract position and orientation
            position = command.get('position')
            orientation = command.get('orientation')
            
            if position is None and orientation is None:
                return {"status": "error", "message": "No position or orientation specified"}
            
            # Validate position if provided
            if position is not None:
                if not self._validate_position(position):
                    return {"status": "error", "message": "Invalid position - outside safety limits"}
                
                # Check for excessive movement
                if self.current_position is not None:
                    distance = np.linalg.norm(np.array(position) - np.array(self.current_position))
                    if distance > self.max_position_change:
                        return {"status": "error", "message": f"Movement too large: {distance:.3f}m (max: {self.max_position_change}m)"}
            
            # Validate orientation if provided
            if orientation is not None:
                if not self._validate_orientation(orientation):
                    return {"status": "error", "message": "Invalid orientation - outside safety limits"}
            
            # Update targets
            if position is not None:
                self.target_position = np.array(position)
            if orientation is not None:
                self.target_orientation = np.array(orientation)
            
            # Update command timestamp
            self.last_command_time = time.time()
            
            return {
                "status": "success", 
                "message": "Command accepted",
                "target_position": self.target_position.tolist() if self.target_position is not None else None,
                "target_orientation": self.target_orientation.tolist() if self.target_orientation is not None else None
            }
            
        except Exception as e:
            return {"status": "error", "message": f"Move command error: {str(e)}"}
    
    def _handle_stop_command(self, command: Dict[str, Any]) -> Dict[str, Any]:
        """Handle stop command."""
        self.target_position = None
        self.target_orientation = None
        return {"status": "success", "message": "Stop command accepted"}
    
    def _handle_status_command(self, command: Dict[str, Any]) -> Dict[str, Any]:
        """Handle status request."""
        return {
            "status": "success",
            "current_position": self.current_position.tolist() if self.current_position is not None else None,
            "current_orientation": self.current_orientation.tolist() if self.current_orientation is not None else None,
            "target_position": self.target_position.tolist() if self.target_position is not None else None,
            "target_orientation": self.target_orientation.tolist() if self.target_orientation is not None else None,
            "emergency_stop": self.emergency_stop,
            "kuka_connected": self.kuka.is_connected
        }
    
    def _has_orientation_control(self) -> bool:
        """Check if orientation control is available."""
        try:
            # Check if the PID controller has orientation methods
            return (hasattr(self.controller, 'compute_orientation_command') and 
                    self.current_orientation is not None)
        except:
            return False
    
    def _handle_emergency_stop_command(self, command: Dict[str, Any]) -> Dict[str, Any]:
        """Handle emergency stop command."""
        self.emergency_stop = True
        self.target_position = None
        self.target_orientation = None
        return {"status": "success", "message": "Emergency stop activated"}
    
    def _validate_position(self, position: list) -> bool:
        """Validate position is within safety limits."""
        try:
            pos = np.array(position)
            if pos.shape != (3,):
                return False
            
            # Check bounds
            if (pos[0] < self.position_limits['x_min'] or pos[0] > self.position_limits['x_max'] or
                pos[1] < self.position_limits['y_min'] or pos[1] > self.position_limits['y_max'] or
                pos[2] < self.position_limits['z_min'] or pos[2] > self.position_limits['z_max']):
                return False
            
            return True
            
        except Exception:
            return False
    
    def _validate_orientation(self, orientation: list) -> bool:
        """Validate orientation is within safety limits."""
        try:
            orient = np.array(orientation)
            if orient.shape != (3,):
                return False
            
            # Check bounds
            if (orient[0] < self.orientation_limits['rx_min'] or orient[0] > self.orientation_limits['rx_max'] or
                orient[1] < self.orientation_limits['ry_min'] or orient[1] > self.orientation_limits['ry_max'] or
                orient[2] < self.orientation_limits['rz_min'] or orient[2] > self.orientation_limits['rz_max']):
                return False
            
            return True
            
        except Exception:
            return False
    
    def _monitor_loop(self):
        """Main control loop for robot movement."""
        while self.is_running and not self.emergency_stop:
            try:
                # Check for emergency stop
                if self.emergency_stop:
                    if self.kuka.is_connected:
                        self.kuka.send_command(np.zeros(6))
                    time.sleep(0.1)
                    continue
                
                # Check command timeout - only timeout if we have active movement targets
                if (self.target_position is not None or self.target_orientation is not None) and \
                   time.time() - self.last_command_time > self.heartbeat_timeout:
                    print("⚠️ Command timeout - stopping movement")
                    self.target_position = None
                    self.target_orientation = None
                    # Send zero commands to stop the robot
                    if self.kuka.is_connected:
                        self.kuka.send_command(np.zeros(6))
                
                # Update current state
                self._update_current_state()
                
                # Execute movement if targets are set, or send zero commands if no targets
                if self.target_position is not None or self.target_orientation is not None:
                    self._execute_movement()
                else:
                    # No active targets - ensure robot is stopped by sending zero commands
                    # But don't spam zero commands constantly - just occasionally
                    if self.kuka.is_connected and time.time() % 5 < 0.1:  # Every 5 seconds
                        self.kuka.send_command(np.zeros(6))
                
                time.sleep(1.0 / config.CONTROL_FREQUENCY)
                
            except Exception as e:
                print(f"⚠️ Error in monitor loop: {e}")
                # Send zero commands on error to stop robot
                if self.kuka.is_connected:
                    self.kuka.send_command(np.zeros(6))
                time.sleep(0.1)
    
    def _update_current_state(self):
        """Update current position and orientation from KUKA."""
        try:
            feedback = self.kuka.get_feedback()
            if feedback:
                # Position is a 6-element array: [x, y, z, roll, pitch, yaw]
                position_data = feedback['position']
                if len(position_data) >= 6:
                    self.current_position = position_data[:3]  # [x, y, z]
                    self.current_orientation = position_data[3:6]  # [roll, pitch, yaw]
                elif len(position_data) >= 3:
                    self.current_position = position_data[:3]  # [x, y, z]
                    self.current_orientation = None  # No orientation data
                else:
                    print(f"⚠️ Unexpected feedback format: {len(position_data)} elements")
        except Exception as e:
            print(f"⚠️ Error updating state: {e}")
    
    def _execute_movement(self):
        """Execute movement towards target position/orientation."""
        try:
            if not self.kuka.is_connected:
                return
            
            # Calculate velocity command
            velocity_command = np.zeros(6)
            targets_reached = True  # Track if all targets are reached
            
            # Position control
            if self.target_position is not None and self.current_position is not None:
                pos_error = self.target_position - self.current_position
                distance = np.linalg.norm(pos_error)
                
                if distance > self.min_position_change:
                    # Use PID controller for smooth movement with speed multiplier
                    velocity_command[:3] = self.controller.compute_position_command(
                        self.target_position, 
                        self.current_position, 
                        np.zeros(3), 
                        config.DT
                    ) * self.position_speed_multiplier
                    targets_reached = False  # Still moving to position target
                else:
                    # Target reached - clear target but keep zero velocity
                    print(f"✅ Position target reached: {self.target_position}")
                    if self.current_orientation is not None:
                        print(f"   Current orientation: rx={self.current_orientation[0]:.3f}, ry={self.current_orientation[1]:.3f}, rz={self.current_orientation[2]:.3f}")
                    self.target_position = None
            
            # Orientation control (only if orientation data is available)
            if (self.target_orientation is not None and 
                self.current_orientation is not None and 
                self._has_orientation_control()):
                
                orient_error = self.target_orientation - self.current_orientation
                orient_distance = np.linalg.norm(orient_error)
                
                if orient_distance > 0.002:  # ~0.1 degrees (reduced from 0.3 degrees)
                    try:
                        # Use PID controller for orientation with speed multiplier
                        velocity_command[3:] = self.controller.compute_orientation_command(
                            self.target_orientation,
                            self.current_orientation,
                            np.zeros(3),
                            config.DT
                        ) * self.orientation_speed_multiplier
                        targets_reached = False  # Still moving to orientation target
                    except AttributeError:
                        # Fallback: simple proportional control for orientation with speed multiplier
                        kp_orient = 0.3
                        velocity_command[3:] = kp_orient * orient_error * self.orientation_speed_multiplier
                        targets_reached = False  # Still moving to orientation target
                else:
                    # Target reached - clear target but keep zero velocity
                    print(f"✅ Orientation target reached: rx={self.target_orientation[0]:.3f}, ry={self.target_orientation[1]:.3f}, rz={self.target_orientation[2]:.3f}")
                    if self.current_position is not None:
                        print(f"   Current position: x={self.current_position[0]:.3f}, y={self.current_position[1]:.3f}, z={self.current_position[2]:.3f}")
                    self.target_orientation = None
            
            # Always send velocity command to KUKA
            # If targets are reached, this will be zeros (stopping the robot)
            # If targets are not reached, this will be the calculated velocity
            self.kuka.send_command(velocity_command)
            
            # Log when all targets are reached and robot is stopped
            if targets_reached and np.allclose(velocity_command, 0):
                print("🛑 All targets reached - robot stopped")
                
        except Exception as e:
            print(f"⚠️ Error executing movement: {e}")
            # Emergency stop on error - send zero commands
            self.kuka.send_command(np.zeros(6))
            self.emergency_stop = True


def signal_handler(signum, frame):
    """Handle system signals for graceful shutdown."""
    print(f"\n🛑 Received signal {signum}. Shutting down gracefully...")
    if controller:
        controller.stop()
    sys.exit(0)


def main():
    """Main function."""
    global controller
    
    print("🚀 Starting Standalone KUKA Motion Controller")
    print("=" * 50)
    
    # Parse command line arguments
    command_port = 5000
    if len(sys.argv) > 1:
        try:
            command_port = int(sys.argv[1])
        except ValueError:
            print("❌ Invalid port number. Using default port 5000.")
    
    # Create controller
    controller = StandaloneController(command_port)
    
    # Set up signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        # Start controller
        if controller.start():
            print("✅ Controller started successfully")
            print("📡 Waiting for commands...")
            print("💡 Send JSON commands to the TCP port")
            print("💡 Example: {'type': 'move', 'position': [0.4, 0.0, 0.43]}")
            print("💡 Example: {'type': 'status'}")
            print("💡 Example: {'type': 'emergency_stop'}")
            
            # Keep main thread alive
            while controller.is_running:
                time.sleep(1)
        else:
            print("❌ Failed to start controller")
            return 1
            
    except KeyboardInterrupt:
        print("\n🛑 Keyboard interrupt received")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
    finally:
        if controller:
            controller.stop()
    
    return 0


if __name__ == "__main__":
    controller = None
    sys.exit(main())

