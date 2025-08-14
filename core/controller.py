"""
Closed-loop controller for KUKA motion control.
Handles trajectory tracking with safety limits and bounds checking.
"""

import numpy as np
import time
from typing import Optional, Dict, Any
import config
from core.trajectory import Trajectory


class SafetyLimiter:
    """Safety layer for velocity and acceleration limiting."""
    
    def __init__(self, actual_speed_limit=None, actual_accel_limit=None):
        self.last_velocity = np.zeros(3)
        self.last_time = time.time()
        self.actual_speed_limit = actual_speed_limit
        self.actual_accel_limit = actual_accel_limit
    
    def limit_velocity(self, velocity: np.ndarray) -> np.ndarray:
        """Apply ACTUAL velocity limits for execution (more aggressive than planning)."""
        if self.actual_speed_limit is not None:
            # Use dual limits actual speed limit - convert scalar to 3D array
            actual_limit = np.array([self.actual_speed_limit] * 3)
            limited_velocity = np.clip(velocity, -actual_limit, actual_limit)
            
            # Debug: Check if velocity was limited
            if np.any(np.abs(velocity) > actual_limit):
                max_velocity = np.max(np.abs(velocity))
                print(f"🚦 Velocity limited: {max_velocity:.3f} m/s → {np.max(np.abs(limited_velocity)):.3f} m/s")
            
            return limited_velocity
        else:
            # Fall back to config default
            return np.clip(velocity, -config.MAX_VELOCITY, config.MAX_VELOCITY)
    
    def limit_acceleration(self, velocity: np.ndarray, dt: float) -> np.ndarray:
        """Apply ACTUAL acceleration limits for execution (more aggressive than planning)."""
        acceleration = (velocity - self.last_velocity) / dt
        
        if self.actual_accel_limit is not None:
            # Use dual limits actual acceleration limit - convert scalar to 3D array
            actual_limit = np.array([self.actual_accel_limit] * 3)
            acceleration = np.clip(acceleration, -actual_limit, actual_limit)
        else:
            # Fall back to config default
            acceleration = np.clip(acceleration, -config.MAX_ACCELERATION, config.MAX_ACCELERATION)
        
        velocity_limited = self.last_velocity + acceleration * dt
        self.last_velocity = velocity_limited
        return velocity_limited
    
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
            
            # Calculate distance to boundary for logging
            min_distance = min([
                x - config.POSITION_LIMITS['x_min'],
                config.POSITION_LIMITS['x_max'] - x,
                y - config.POSITION_LIMITS['y_min'],
                config.POSITION_LIMITS['y_max'] - y,
                z - config.POSITION_LIMITS['z_min'],
                config.POSITION_LIMITS['z_max'] - z
            ])
            
            print(f"⚠️  Position near boundary: {position} (dist={min_distance:.4f}m)")
            print(f"🔄 Correcting to safe position: {corrected_position}")
        
        return bounds_ok, corrected_position


class Controller:
    """
    Closed-loop controller for trajectory tracking.
    Computes xdot commands based on position error and safety limits.
    """
    
    def __init__(self, smooth_commands=False, filter_alpha=None, max_accel_change=None, 
                 actual_speed_limit=None, actual_accel_limit=None):
        self.safety_limiter = SafetyLimiter(actual_speed_limit, actual_accel_limit)
        self.last_error = np.zeros(3)
        self.last_time = time.time()
        
        # Command smoothing for smooth acceleration
        self.last_command = np.zeros(6)
        self.command_filter_alpha = filter_alpha or config.COMMAND_FILTER_ALPHA
        self.max_acceleration_change = max_accel_change or config.MAX_ACCELERATION_CHANGE
        self.smooth_commands = smooth_commands
        
        # Store actual limits for dual limits system
        self.actual_speed_limit = actual_speed_limit
        self.actual_accel_limit = actual_accel_limit
        
        # Debug output for dual limits
        if actual_speed_limit is not None:
            print(f"🎯 Controller using ACTUAL speed limit: {actual_speed_limit:.3f} m/s")
        if actual_accel_limit is not None:
            print(f"🎯 Controller using ACTUAL acceleration limit: {actual_accel_limit:.3f} m/s²")
    
    def compute_command(self, desired_state: Dict[str, Any], 
                       actual_position: np.ndarray, 
                       dt: float,
                       actual_orientation: np.ndarray = None) -> np.ndarray:
        """
        Compute xdot command based on desired vs actual position.
        
        Args:
            desired_state: Dictionary with 'position' and 'velocity' keys
            actual_position: Current position from KUKA feedback
            dt: Time step
            
        Returns:
            xdot command (6-element array: [vx, vy, vz, ωx, ωy, ωz])
        """
        desired_position = desired_state['position']
        
        # Check position bounds with padding
        bounds_ok, corrected_position = self.safety_limiter.check_position_bounds(actual_position)
        
        # If position is near boundaries, create a safety correction command
        safety_correction = np.zeros(3)
        if not bounds_ok:
            # Calculate correction needed to move robot back to safe zone
            safety_correction = (corrected_position - actual_position) * config.Kp * 0.5  # Gentler correction
        
        # Compute position error (always use actual position for error calculation)
        error = desired_position - actual_position
        
        # Proportional control
        xdot_cmd = config.Kp * error
        
        # Add safety correction if needed
        xdot_cmd += safety_correction
        
        # Optional: Add derivative term
        if np.any(config.Kd > 0):
            error_rate = (error - self.last_error) / dt
            xdot_cmd += config.Kd * error_rate
            self.last_error = error
        
        # Optional: Add feedforward velocity
        if 'velocity' in desired_state:
            xdot_cmd += desired_state['velocity']
        
        # Apply ACTUAL safety limits for execution (more aggressive than planning)
        # This allows the controller to execute the smooth trajectory more aggressively
        xdot_cmd = self.safety_limiter.limit_velocity(xdot_cmd)
        xdot_cmd = self.safety_limiter.limit_acceleration(xdot_cmd, dt)
        
        # Handle orientation control if orientation data is available
        orientation_cmd = np.zeros(3)
        if actual_orientation is not None and 'orientation' in desired_state:
            desired_orientation = desired_state['orientation']
            
            # Process orientation to handle rx discontinuity
            from utils.orientation import process_kuka_orientation
            desired_processed = process_kuka_orientation(desired_orientation)
            actual_processed = process_kuka_orientation(actual_orientation)
            
            # Compute orientation error
            orientation_error = desired_processed - actual_processed
            
            # Proportional control for orientation (separate gains)
            orientation_kp = np.array([1.0, 1.0, 1.0])  # rx, ry, rz (rz now controlled)
            orientation_cmd = orientation_kp * orientation_error
            
            # Add angular velocity feedforward if available
            if 'angular_velocity' in desired_state:
                orientation_cmd += desired_state['angular_velocity']
            
            # Apply angular velocity limits
            orientation_cmd = np.clip(orientation_cmd, -config.MAX_ANGULAR_VELOCITY, config.MAX_ANGULAR_VELOCITY)
        
        # Combine position and orientation commands
        xdot_full = np.concatenate([xdot_cmd, orientation_cmd])
        
        # Apply command smoothing for smooth acceleration (only if enabled)
        if self.smooth_commands:
            xdot_full = self._smooth_command(xdot_full)
        
        # Store last command for next iteration
        self.last_command = xdot_full.copy()
        
        return xdot_full
    
    def _smooth_command(self, command: np.ndarray) -> np.ndarray:
        """
        Smooth the command to prevent sudden acceleration changes.
        
        Args:
            command: Raw command from controller
            
        Returns:
            Smoothed command
        """
        # Apply low-pass filter to smooth commands
        smoothed = (self.command_filter_alpha * command + 
                   (1 - self.command_filter_alpha) * self.last_command)
        
        # Limit maximum change per step to prevent sudden jumps
        max_change = self.max_acceleration_change * config.DT
        change = smoothed - self.last_command
        change_magnitude = np.linalg.norm(change)
        
        if change_magnitude > max_change:
            # Normalize and scale to respect maximum change
            change_normalized = change / change_magnitude * max_change
            smoothed = self.last_command + change_normalized
        
        return smoothed
    
    def emergency_stop(self) -> np.ndarray:
        """Return zero velocity command for emergency stop."""
        return np.zeros(6)


class ControlLoop:
    """
    Main control loop that coordinates trajectory execution.
    """
    
    def __init__(self, trajectory: Trajectory, kuka_interface, smooth_commands=False, 
                 filter_alpha=None, max_accel_change=None, actual_speed_limit=None, 
                 actual_accel_limit=None):
        self.trajectory = trajectory
        self.kuka_interface = kuka_interface
        self.controller = Controller(smooth_commands, filter_alpha, max_accel_change, 
                                   actual_speed_limit, actual_accel_limit)
        self.start_time = None
        self.is_running = False
        
    def start(self):
        """Start the control loop."""
        self.start_time = time.time()
        self.is_running = True
        print("🚀 Starting control loop...")
    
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
        
        # Compute control command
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