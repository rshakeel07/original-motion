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
            # Convert to little-endian doubles (6 doubles = 48 bytes)
            data = struct.pack('<6d', *xdot)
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
            
            print(f"✅ Connection test successful. Current position: {feedback['position'][:3]}")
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
    Simulates position feedback and command acceptance.
    """
    
    def __init__(self):
        # Start at home position
        import config
        self.current_position = np.array([*config.HOME_POSITION, 0.0, 0.0, 0.0])
        self.current_velocity = np.zeros(6)
        self.is_connected = False
        self.start_time = None
    
    def connect(self) -> bool:
        """Simulate connection."""
        self.is_connected = True
        self.start_time = time.time()
        print("✅ Connected to Mock KUKA")
        return True
    
    def disconnect(self):
        """Simulate disconnection."""
        self.is_connected = False
        print("🔌 Disconnected from Mock KUKA")
    
    def send_command(self, xdot: np.ndarray) -> bool:
        """
        Simulate command sending and update mock position.
        """
        if not self.is_connected:
            return False
        
        # Simple integration for mock position update
        dt = config.DT
        self.current_velocity = xdot
        self.current_position[:3] += xdot[:3] * dt  # Update xyz position
        
        return True
    
    def get_feedback(self) -> Optional[Dict[str, Any]]:
        """
        Return mock feedback data.
        """
        if not self.is_connected:
            return None
        
        return {
            'position': self.current_position.copy(),
            'velocity': self.current_velocity.copy(),
            'timestamp': time.time()
        }
    
    def test_connection(self) -> bool:
        """Test mock connection."""
        return self.connect() 