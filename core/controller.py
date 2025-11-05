"""
PID-based controller for KUKA motion control.
Provides smooth trajectory tracking with proportional, integral, and derivative control.
"""

import numpy as np
import time
from typing import Optional, Dict, Any
import config
from core.trajectory import Trajectory


class PIDController:
    """
    PID controller for smooth trajectory tracking.
    Handles position and orientation control separately.
    """
    
    def __init__(self, kp_pos=None, ki_pos=None, kd_pos=None, 
                 kp_orient=None, ki_orient=None, kd_orient=None):
        # Position control gains - much more conservative for safety
        self.kp_pos = kp_pos or np.array([0.5, 0.5, 0.5])  # Proportional gains for xyz (reduced from 2.0)
        self.ki_pos = ki_pos or np.array([0.01, 0.01, 0.01])  # Integral gains for xyz (reduced from 0.1)
        self.kd_pos = kd_pos or np.array([0.1, 0.1, 0.1])  # Derivative gains for xyz (reduced from 0.5)
        
        # Orientation control gains - conservative
        self.kp_orient = kp_orient or np.array([0.3, 0.3, 0.3])  # Proportional gains for rx, ry, rz (reduced from 1.0)
        self.ki_orient = ki_orient or np.array([0.01, 0.01, 0.01])  # Integral gains for rx, ry, rz (reduced from 0.05)
        self.kd_orient = kd_orient or np.array([0.05, 0.05, 0.05])  # Derivative gains for rx, ry, rz (reduced from 0.2)
        
        # Initialize error accumulators
        self.position_error_integral = np.zeros(3)
        self.orientation_error_integral = np.zeros(3)
        
        # Previous errors for derivative calculation
        self.last_position_error = np.zeros(3)
        self.last_orientation_error = np.zeros(3)
        
        # Anti-windup limits for integral terms
        self.max_integral_position = np.array([0.5, 0.5, 0.5])  # Maximum integral contribution
        self.max_integral_orientation = np.array([0.2, 0.2, 0.2])  # Maximum integral contribution
        
        # Output limits
        self.max_velocity = config.MAX_VELOCITY
        self.max_angular_velocity = config.MAX_ANGULAR_VELOCITY
        
        print(f"🎯 PID Controller initialized:")
        print(f"   Position gains - Kp: {self.kp_pos}, Ki: {self.ki_pos}, Kd: {self.kd_pos}")
        print(f"   Orientation gains - Kp: {self.kp_orient}, Ki: {self.ki_orient}, Kd: {self.kd_orient}")
    
    def reset_integrals(self):
        """Reset integral error accumulators."""
        self.position_error_integral = np.zeros(3)
        self.orientation_error_integral = np.zeros(3)
        self.last_position_error = np.zeros(3)
        self.last_orientation_error = np.zeros(3)
        print("🔄 PID Controller integrals reset")
    
    def compute_position_command(self, desired_position: np.ndarray, actual_position: np.ndarray,
                               desired_velocity: np.ndarray, dt: float) -> np.ndarray:
        """
        Compute position control command using PID control.
        
        Args:
            desired_position: Target position [x, y, z]
            actual_position: Current position [x, y, z]
            desired_velocity: Feedforward velocity [vx, vy, vz] (small correction)
            dt: Time step
            
        Returns:
            Velocity command [vx, vy, vz]
        """
        # Calculate position error
        position_error = desired_position - actual_position
        
        # Proportional term - this should be the main control signal
        p_term = self.kp_pos * position_error
        
        # Integral term with anti-windup
        self.position_error_integral += position_error * dt
        # Clamp integral to prevent windup
        self.position_error_integral = np.clip(self.position_error_integral, 
                                             -self.max_integral_position, 
                                             self.max_integral_position)
        i_term = self.ki_pos * self.position_error_integral
        
        # Derivative term
        position_error_rate = (position_error - self.last_position_error) / dt
        d_term = self.kd_pos * position_error_rate
        
        # Store current error for next iteration
        self.last_position_error = position_error.copy()
        
        # For now, use only proportional control for stability
        # desired_velocity provides the base movement, P term provides correction
        velocity_command = desired_velocity + p_term
        
        # Apply velocity limits
        velocity_command = np.clip(velocity_command, -self.max_velocity, self.max_velocity)
        
        return velocity_command
    
    def compute_orientation_command(self, desired_orientation: np.ndarray, actual_orientation: np.ndarray,
                                  desired_angular_velocity: np.ndarray, dt: float) -> np.ndarray:
        """
        Compute orientation control command using PID control.
        
        Args:
            desired_orientation: Target orientation [rx, ry, rz]
            actual_orientation: Current orientation [rx, ry, rz]
            desired_angular_velocity: Feedforward angular velocity [ωx, ωy, ωz]
            dt: Time step
            
        Returns:
            Angular velocity command [ωx, ωy, ωz]
        """
        # Process orientation to handle rx discontinuity
        from utils.orientation import process_kuka_orientation
        desired_processed = process_kuka_orientation(desired_orientation)
        actual_processed = process_kuka_orientation(actual_orientation)
        
        # Calculate orientation error
        orientation_error = desired_processed - actual_processed
        
        # Proportional term
        p_term = self.kp_orient * orientation_error
        
        # Integral term with anti-windup
        self.orientation_error_integral += orientation_error * dt
        # Clamp integral to prevent windup
        self.orientation_error_integral = np.clip(self.orientation_error_integral,
                                                -self.max_integral_orientation,
                                                self.max_integral_orientation)
        i_term = self.ki_orient * self.orientation_error_integral
        
        # Derivative term
        orientation_error_rate = (orientation_error - self.last_orientation_error) / dt
        d_term = self.kd_orient * orientation_error_rate
        
        # Store current error for next iteration
        self.last_orientation_error = orientation_error.copy()
        
        # For now, use only proportional control for stability
        # desired_angular_velocity provides the base movement, P term provides correction
        angular_velocity_command = desired_angular_velocity + p_term
        
        # Apply angular velocity limits
        angular_velocity_command = np.clip(angular_velocity_command, 
                                         -self.max_angular_velocity, 
                                         self.max_angular_velocity)
        
        return angular_velocity_command
    
    def compute_command(self, desired_state: Dict[str, Any], 
                       actual_position: np.ndarray, 
                       dt: float,
                       actual_orientation: np.ndarray = None) -> np.ndarray:
        """
        Compute complete control command (position + orientation).
        
        Args:
            desired_state: Dictionary with 'position', 'velocity', 'orientation', 'angular_velocity' keys
            actual_position: Current position from KUKA feedback [x, y, z]
            dt: Time step
            actual_orientation: Current orientation from KUKA feedback [rx, ry, rz]
            
        Returns:
            Complete command [vx, vy, vz, ωx, ωy, ωz]
        """
        # Extract desired values
        desired_position = desired_state['position']
        desired_velocity = desired_state.get('velocity', np.zeros(3))
        
        # Compute position command
        position_command = self.compute_position_command(
            desired_position, actual_position, desired_velocity, dt
        )
        
        # Compute orientation command if orientation data is available
        if actual_orientation is not None and 'orientation' in desired_state:
            desired_orientation = desired_state['orientation']
            desired_angular_velocity = desired_state.get('angular_velocity', np.zeros(3))
            
            orientation_command = self.compute_orientation_command(
                desired_orientation, actual_orientation, desired_angular_velocity, dt
            )
        else:
            # No orientation control - use zeros
            orientation_command = np.zeros(3)
        
        # Combine position and orientation commands
        full_command = np.concatenate([position_command, orientation_command])
        
        return full_command


class SafetyLimiter:
    """Simple safety layer for position bounds checking."""
    
    def __init__(self):
        pass
    
    def check_position_bounds(self, position: np.ndarray) -> tuple[bool, np.ndarray]:
        """
        Check if position is within safety bounds with padding.
        Returns (is_safe, corrected_position).
        """
        x, y, z = position[0], position[1], position[2]
        
        # Use padding from config
        PADDING = config.SAFETY_PADDING
        
        # Calculate padded bounds
        padded_bounds = {
            'x_min': config.POSITION_LIMITS['x_min'] + PADDING,
            'x_max': config.POSITION_LIMITS['x_max'] - PADDING,
            'y_min': config.POSITION_LIMITS['y_min'] + PADDING,
            'y_max': config.POSITION_LIMITS['y_max'] - PADDING,
            'z_min': config.POSITION_LIMITS['z_min'] + PADDING,
            'z_max': config.POSITION_LIMITS['z_max'] - PADDING
        }
        
        # Check if within padded bounds
        bounds_ok = (
            padded_bounds['x_min'] <= x <= padded_bounds['x_max'] and
            padded_bounds['y_min'] <= y <= padded_bounds['y_max'] and
            padded_bounds['z_min'] <= z <= padded_bounds['z_max']
        )
        
        # If out of padded bounds, calculate corrected position
        corrected_position = position.copy()
        if not bounds_ok:
            # Move position back within padded bounds
            corrected_position[0] = np.clip(x, padded_bounds['x_min'], padded_bounds['x_max'])
            corrected_position[1] = np.clip(y, padded_bounds['y_min'], padded_bounds['y_max'])
            corrected_position[2] = np.clip(z, padded_bounds['z_min'], padded_bounds['z_max'])
            
            print(f"⚠️  Position near boundary: {position}")
            print(f"🔄 Correcting to safe position: {corrected_position}")
        
        return bounds_ok, corrected_position


class Controller:
    """
    Main controller that coordinates PID control and safety.
    """
    
    def __init__(self, pid_gains=None):
        self.pid_controller = PIDController(**pid_gains) if pid_gains else PIDController()
        self.safety_limiter = SafetyLimiter()
    
    def compute_command(self, desired_state: Dict[str, Any], 
                       actual_position: np.ndarray, 
                       dt: float,
                       actual_orientation: np.ndarray = None) -> np.ndarray:
        """
        Compute control command using PID control.
        
        Args:
            desired_state: Dictionary with trajectory state
            actual_position: Current position from KUKA feedback
            dt: Time step
            actual_orientation: Current orientation from KUKA feedback
            
        Returns:
            Control command [vx, vy, vz, ωx, ωy, ωz]
        """
        # Check position bounds
        bounds_ok, corrected_position = self.safety_limiter.check_position_bounds(actual_position)
        
        # Use corrected position if out of bounds
        safe_position = corrected_position if not bounds_ok else actual_position
        
        # Compute PID command
        command = self.pid_controller.compute_command(
            desired_state, safe_position, dt, actual_orientation
        )
        
        return command
    
    def reset_controller(self):
        """Reset PID controller integrals."""
        self.pid_controller.reset_integrals()
    
    def emergency_stop(self) -> np.ndarray:
        """Return zero velocity command for emergency stop."""
        return np.zeros(6)


class ControlLoop:
    """
    Main control loop that coordinates trajectory execution with PID control.
    """
    
    def __init__(self, trajectory: Trajectory, kuka_interface, pid_gains=None):
        self.trajectory = trajectory
        self.kuka_interface = kuka_interface
        self.controller = Controller(pid_gains)
        self.start_time = None
        self.is_running = False
        
    def start(self):
        """Start the control loop."""
        self.start_time = time.time()
        self.is_running = True
        self.controller.reset_controller()  # Reset PID integrals
        print("🚀 Starting PID control loop...")
    
    def stop(self):
        """Stop the control loop."""
        self.is_running = False
        print("🛑 Stopping control loop...")
    
    def step(self) -> bool:
        """
        Execute one control step.
        
        Returns:
            True if trajectory is still running, False if finished
        """
        if not self.is_running:
            return False
        
        current_time = time.time() - self.start_time
        
        # Check if trajectory is finished
        if self.trajectory.is_finished(current_time):
            print("✅ Trajectory completed")
            return False
        
        # Get desired state from trajectory
        desired_state = self.trajectory.get_full_state(current_time)
        
        # Get actual position and orientation from KUKA
        try:
            feedback = self.kuka_interface.get_feedback()
            actual_position = feedback['position'][:3]  # xyz only
            actual_orientation = feedback['position'][3:6] if len(feedback['position']) >= 6 else None
        except Exception as e:
            print(f"❌ Failed to get KUKA feedback: {e}")
            return False
        
        # Compute PID control command
        xdot_cmd = self.controller.compute_command(
            desired_state, actual_position, config.DT, actual_orientation
        )
        
        # Send command to KUKA
        try:
            self.kuka_interface.send_command(xdot_cmd)
        except Exception as e:
            print(f"❌ Failed to send command to KUKA: {e}")
            return False
        
        return True
    
    def run(self):
        """Run the complete control loop."""
        self.start()
        
        try:
            while self.step():
                time.sleep(config.DT)
        except KeyboardInterrupt:
            print("\n⚠️  Emergency stop requested!")
            self.kuka_interface.send_command(np.zeros(6))
        finally:
            # SAFETY: Send zero command when control loop stops
            print("🛑 Control loop stopping - sending zero command...")
            try:
                self.kuka_interface.send_command(np.zeros(6))
            except Exception as e:
                print(f"⚠️  Warning: Could not send stop command: {e}")
            self.stop() 