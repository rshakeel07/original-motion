"""
KUKA interface for TCP communication.
Handles sending xdot commands and receiving feedback.
"""

import socket
import struct
import time
import numpy as np
from typing import Dict, Any, Optional
import config
from utils.orientation import process_kuka_orientation, format_orientation_display


class KUKAInterface:
    """
    TCP interface for communicating with KUKA robot.
    Sends xdot commands and receives position feedback.
    """
    
    def __init__(self):
        self.socket = None
        self.is_connected = False
        
    def connect(self) -> bool:
        """
        Establish single TCP connection to KUKA.
        
        Returns:
            True if connection successful, False otherwise
        """
        try:
            # Single bidirectional connection
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(config.TIMEOUT_SECONDS)
            self.socket.connect((config.KUKA_HOST, config.KUKA_PORT))
            
            self.is_connected = True
            print(f"✅ Connected to KUKA at {config.KUKA_HOST}:{config.KUKA_PORT}")
            return True
            
        except Exception as e:
            print(f"❌ Failed to connect to KUKA: {e}")
            self.is_connected = False
            return False
    
    def disconnect(self):
        """Close TCP connection."""
        if self.socket:
            self.socket.close()
        self.is_connected = False
        print("🔌 Disconnected from KUKA")
    
    def _recv_all(self, sock: socket.socket, nbytes: int) -> Optional[bytes]:
        """
        Receive exactly nbytes from socket.
        Based on the pattern from manual_frame_grab.py
        """
        data = b''
        while len(data) < nbytes:
            try:
                packet = sock.recv(nbytes - len(data))
                if not packet:
                    return None
                data += packet
            except socket.timeout:
                return None
        return data
    
    def send_command(self, xdot: np.ndarray) -> bool:
        """
        Send xdot command to KUKA.
        
        Args:
            xdot: 6-element array [vx, vy, vz, ωx, ωy, ωz]
            
        Returns:
            True if sent successfully, False otherwise
        """
        if not self.is_connected or not self.socket:
            print("❌ Not connected to KUKA")
            return False
        
        try:
            # Apply coordinate frame correction for orientation commands
            # This inverts the angular velocity signs to match KUKA's coordinate frame
            corrected_xdot = xdot.copy()
            corrected_xdot[3:5] = -xdot[3:5]  # Invert angular velocities (ωx, ωy)
            corrected_xdot[5] = xdot[5]  # Keep ωz (Rz) as is - no inversion for actual KUKA
            
            # Convert to little-endian doubles (6 doubles = 48 bytes)
            data = struct.pack('<6d', *corrected_xdot)
            self.socket.sendall(data)
            return True
            
        except Exception as e:
            print(f"❌ Failed to send command: {e}")
            return False
    
    def get_feedback(self) -> Optional[Dict[str, Any]]:
        """
        Get position feedback from KUKA.
        
        Returns:
            Dictionary with 'position' and 'velocity' keys, or None if failed
        """
        if not self.is_connected or not self.socket:
            print("❌ Not connected to KUKA")
            return None
        
        try:
            # Flush stale data (based on manual_frame_grab.py pattern)
            self.socket.setblocking(0)
            try:
                while True:
                    self.socket.recv(1024)
            except BlockingIOError:
                pass
            self.socket.setblocking(1)
            
            # Read feedback data (37 doubles: matches your existing system)
            data = self._recv_all(self.socket, config.FEEDBACK_BYTES)
            if data is None:
                print("❌ No feedback data received")
                return None
            
            # Unpack the data (37 doubles)
            feedback_array = struct.unpack('<37d', data)
            
            # Extract position and velocity (based on your manual_frame_grab.py format)
            position = np.array(feedback_array[0:6])  # [x, y, z, roll, pitch, yaw]
            velocity = np.array(feedback_array[6:9])  # Velocity at indices 6, 7, 8 (xyz velocities)
            
            return {
                'position': position,
                'velocity': velocity,
                'timestamp': time.time()
            }
            
        except Exception as e:
            print(f"❌ Failed to get feedback: {e}")
            return None
    
    def test_connection(self) -> bool:
        """
        Test the connection by sending a zero command and checking feedback.
        
        Returns:
            True if test successful, False otherwise
        """
        if not self.connect():
            return False
        
        try:
            # Send zero command
            zero_cmd = np.zeros(6)
            if not self.send_command(zero_cmd):
                return False
            
            # Try to get feedback
            feedback = self.get_feedback()
            if feedback is None:
                return False
            
            position = feedback['position'][:3]
            raw_orientation = feedback['position'][3:6]  # roll, pitch, yaw
            
            # Process orientation data
            processed_orientation = process_kuka_orientation(raw_orientation)
            
            print(f"✅ Connection test successful.")
            print(f"   Position (x, y, z): {position}")
            print(format_orientation_display(raw_orientation, processed_orientation))
            return True
            
        except Exception as e:
            print(f"❌ Connection test failed: {e}")
            return False
        finally:
            # SAFETY: Send zero command before disconnecting
            try:
                self.send_command(np.zeros(6))
            except Exception as e:
                print(f"⚠️  Warning: Could not send final stop command: {e}")
            self.disconnect()


class MockKUKAInterface:
    """
    Mock interface for testing without real KUKA hardware.
    Simulates position feedback and command acceptance with realistic dynamics.
    """
    
    def __init__(self):
        # Start at home position
        import config
        self.current_position = np.array([*config.HOME_POSITION, np.pi, 0.0, -np.pi])  # rx=π, ry=0, rz=-π (pointing down)
        self.current_velocity = np.zeros(6)
        self.target_velocity = np.zeros(6)  # Target velocity from commands
        self.is_connected = False
        self.start_time = None
        self.last_update_time = None
        
        # Mock robot dynamics parameters
        self.velocity_response_time = 0.1  # Time constant for velocity response (100ms)
        self.max_acceleration = 2.0  # m/s² per axis
        self.position_noise_std = 0.00005  # 0.05mm position noise (reduced from 1mm)
    
    def connect(self) -> bool:
        """Simulate connection."""
        self.is_connected = True
        self.start_time = time.time()
        self.last_update_time = time.time()
        print("✅ Connected to Mock KUKA")
        return True
    
    def disconnect(self):
        """Simulate disconnection."""
        self.is_connected = False
        print("🔌 Disconnected from Mock KUKA")
    
    def send_command(self, xdot: np.ndarray) -> bool:
        """
        Simulate command sending and update mock position with realistic dynamics.
        """
        if not self.is_connected:
            return False
        
        current_time = time.time()
        dt = current_time - self.last_update_time
        self.last_update_time = current_time
        
        # Update target velocity from command
        self.target_velocity = xdot.copy()
        
        # Simulate realistic velocity response (first-order system)
        velocity_error = self.target_velocity - self.current_velocity
        velocity_rate = velocity_error / self.velocity_response_time
        
        # Limit acceleration
        max_velocity_change = self.max_acceleration * dt
        velocity_rate = np.clip(velocity_rate, -max_velocity_change, max_velocity_change)
        
        # Update velocity
        self.current_velocity += velocity_rate * dt
        
        # Update position using current velocity
        self.current_position[:3] += self.current_velocity[:3] * dt
        
        # Update orientation using angular velocity (indices 3-5)
        # Apply the same dynamics as position for realistic simulation
        orientation_velocity_error = self.target_velocity[3:6] - self.current_velocity[3:6]
        orientation_velocity_rate = orientation_velocity_error / self.velocity_response_time
        
        # Limit angular acceleration
        max_angular_velocity_change = self.max_acceleration * dt
        orientation_velocity_rate = np.clip(orientation_velocity_rate, -max_angular_velocity_change, max_angular_velocity_change)
        
        # Update angular velocity
        self.current_velocity[3:6] += orientation_velocity_rate * dt
        
        # Update orientation using current angular velocity
        self.current_position[3:6] += self.current_velocity[3:6] * dt
        
        # Add small position noise for realism
        import random
        noise = np.random.normal(0, self.position_noise_std, 3)
        self.current_position[:3] += noise
        
        # Add small orientation noise for realism
        orientation_noise = np.random.normal(0, 0.001, 3)  # Small orientation noise
        self.current_position[3:6] += orientation_noise
        
        return True
    
    def get_feedback(self) -> Optional[Dict[str, Any]]:
        """
        Return mock feedback data with realistic dynamics.
        """
        if not self.is_connected:
            return None
        
        # Simulate realistic feedback delay and noise
        current_time = time.time()
        
        # Add small velocity noise
        velocity_noise = np.random.normal(0, 0.0001, 6)  # 1mm/s velocity noise (reduced from 1cm/s)
        noisy_velocity = self.current_velocity + velocity_noise
        
        return {
            'position': self.current_position.copy(),
            'velocity': noisy_velocity,
            'timestamp': current_time
        }
    
    def test_connection(self) -> bool:
        """Test mock connection."""
        if not self.connect():
            return False
        
        try:
            # Get feedback to show current position and orientation
            feedback = self.get_feedback()
            if feedback is None:
                return False
            
            position = feedback['position'][:3]
            raw_orientation = feedback['position'][3:6]  # roll, pitch, yaw
            
            # Process orientation data
            processed_orientation = process_kuka_orientation(raw_orientation)
            
            print(f"✅ Mock connection test successful.")
            print(f"   Position (x, y, z): {position}")
            print(format_orientation_display(raw_orientation, processed_orientation))
            return True
            
        except Exception as e:
            print(f"❌ Mock connection test failed: {e}")
            return False
        finally:
            self.disconnect() 