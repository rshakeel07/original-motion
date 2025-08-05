"""
Trajectory management with spline-based time-parameterized paths.
Supports smooth interpolation and velocity computation.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from typing import List, Tuple, Optional
import config


class Trajectory:
    """
    Time-parameterized trajectory using cubic splines.
    Provides smooth position and velocity evaluation.
    """
    
    def __init__(self, times: List[float], positions: List[List[float]], 
                 orientations: Optional[List[List[float]]] = None):
        """
        Initialize trajectory with waypoints.
        
        Args:
            times: List of time points (seconds)
            positions: List of [x, y, z] positions
            orientations: Optional list of [roll, pitch, yaw] orientations
        """
        self.times = np.array(times)
        self.positions = np.array(positions)
        self.orientations = np.array(orientations) if orientations else None
        
        # Create splines for position
        self.position_spline = CubicSpline(self.times, self.positions, axis=0)
        self.velocity_spline = self.position_spline.derivative()
        
        # Create splines for orientation if provided
        if self.orientations is not None:
            self.orientation_spline = CubicSpline(self.times, self.orientations, axis=0)
            self.angular_velocity_spline = self.orientation_spline.derivative()
        
        self.duration = self.times[-1] - self.times[0]
    
    def get_position(self, t: float) -> np.ndarray:
        """Get position at time t."""
        return self.position_spline(t)
    
    def get_velocity(self, t: float) -> np.ndarray:
        """Get velocity at time t."""
        return self.velocity_spline(t)
    
    def get_orientation(self, t: float) -> Optional[np.ndarray]:
        """Get orientation at time t (if available)."""
        if self.orientations is not None:
            return self.orientation_spline(t)
        return None
    
    def get_angular_velocity(self, t: float) -> Optional[np.ndarray]:
        """Get angular velocity at time t (if available)."""
        if self.orientations is not None:
            return self.angular_velocity_spline(t)
        return None
    
    def is_finished(self, t: float) -> bool:
        """Check if trajectory is finished at time t."""
        return t >= self.duration
    
    def get_full_state(self, t: float) -> dict:
        """Get complete state (position, velocity, orientation) at time t."""
        state = {
            'position': self.get_position(t),
            'velocity': self.get_velocity(t),
            'time': t
        }
        
        if self.orientations is not None:
            state['orientation'] = self.get_orientation(t)
            state['angular_velocity'] = self.get_angular_velocity(t)
        
        return state


class TrajectoryGenerator:
    """Utility class for generating common trajectory types."""
    
    @staticmethod
    def line_trajectory(start_pos: List[float], end_pos: List[float], 
                       duration: float, num_points: int = 50) -> Trajectory:
        """Generate a straight line trajectory."""
        times = np.linspace(0, duration, num_points)
        positions = []
        
        for t in times:
            alpha = t / duration
            pos = np.array(start_pos) * (1 - alpha) + np.array(end_pos) * alpha
            positions.append(pos.tolist())
        
        return Trajectory(times.tolist(), positions)
    
    @staticmethod
    def circle_trajectory(center: List[float], radius: float, 
                         duration: float, num_points: int = 100) -> Trajectory:
        """Generate a circular trajectory."""
        times = np.linspace(0, duration, num_points)
        positions = []
        
        for t in times:
            angle = 2 * np.pi * t / duration
            x = center[0] + radius * np.cos(angle)
            y = center[1] + radius * np.sin(angle)
            z = center[2]
            positions.append([x, y, z])
        
        return Trajectory(times.tolist(), positions)
    
    @staticmethod
    def square_trajectory(center: List[float], side_length: float, 
                         duration: float, num_points: int = 200) -> Trajectory:
        """Generate a square trajectory."""
        times = np.linspace(0, duration, num_points)
        positions = []
        
        for t in times:
            # Parameterize square as function of time
            segment = int(4 * t / duration)
            segment_t = (4 * t / duration - segment) * duration / 4
            
            if segment == 0:  # Bottom edge
                x = center[0] - side_length/2 + side_length * segment_t / (duration/4)
                y = center[1] - side_length/2
            elif segment == 1:  # Right edge
                x = center[0] + side_length/2
                y = center[1] - side_length/2 + side_length * segment_t / (duration/4)
            elif segment == 2:  # Top edge
                x = center[0] + side_length/2 - side_length * segment_t / (duration/4)
                y = center[1] + side_length/2
            else:  # Left edge
                x = center[0] - side_length/2
                y = center[1] + side_length/2 - side_length * segment_t / (duration/4)
            
            z = center[2]
            positions.append([x, y, z])
        
        return Trajectory(times.tolist(), positions)
    
    @staticmethod
    def cube_corners_trajectory(duration: float, num_points: int = 200, use_padding: bool = True) -> Trajectory:
        """
        Generate a trajectory that visits all 8 corners of the safe workspace cube.
        Creates straight-line segments between corners for a proper cube shape.
        
        Args:
            duration: Duration of the trajectory in seconds
            num_points: Number of points to generate
            use_padding: If True, respect safety padding; if False, use full safe zone
        """
        # Get workspace boundaries from config
        if use_padding:
            # Use padded bounds (respects safety padding)
            PADDING = config.SAFETY_PADDING
            x_min = config.POSITION_LIMITS['x_min'] + PADDING
            x_max = config.POSITION_LIMITS['x_max'] - PADDING
            y_min = config.POSITION_LIMITS['y_min'] + PADDING
            y_max = config.POSITION_LIMITS['y_max'] - PADDING
            z_min = config.POSITION_LIMITS['z_min'] + PADDING
            z_max = config.POSITION_LIMITS['z_max'] - PADDING
        else:
            # Use full safe zone (ignores padding)
            x_min, x_max = config.POSITION_LIMITS['x_min'], config.POSITION_LIMITS['x_max']
            y_min, y_max = config.POSITION_LIMITS['y_min'], config.POSITION_LIMITS['y_max']
            z_min, z_max = config.POSITION_LIMITS['z_min'], config.POSITION_LIMITS['z_max']
        
        # Define the 8 corners of the workspace cube
        corners = [
            [x_min, y_min, z_min],  # Bottom-front-left
            [x_max, y_min, z_min],  # Bottom-front-right
            [x_max, y_max, z_min],  # Bottom-back-right
            [x_min, y_max, z_min],  # Bottom-back-left
            [x_min, y_min, z_max],  # Top-front-left
            [x_max, y_min, z_max],  # Top-front-right
            [x_max, y_max, z_max],  # Top-back-right
            [x_min, y_max, z_max],  # Top-back-left
        ]
        
        # Add home position as start and end point
        waypoints = [config.HOME_POSITION] + corners + [config.HOME_POSITION]
        
        # Create dense trajectory with straight-line segments
        times = []
        positions = []
        
        num_waypoints = len(waypoints)
        segment_duration = duration / (num_waypoints - 1)
        
        for i in range(num_waypoints - 1):
            start_pos = waypoints[i]
            end_pos = waypoints[i + 1]
            
            # Create dense points for this segment
            segment_start_time = i * segment_duration
            segment_end_time = (i + 1) * segment_duration
            
            # Generate many points for smooth straight-line motion
            segment_points = max(20, num_points // (num_waypoints - 1))  # Ensure minimum points per segment
            segment_times = np.linspace(segment_start_time, segment_end_time, segment_points)
            
            for j, t in enumerate(segment_times):
                # Linear interpolation for straight lines
                alpha = j / (segment_points - 1) if segment_points > 1 else 0
                pos = np.array(start_pos) * (1 - alpha) + np.array(end_pos) * alpha
                
                times.append(t)
                positions.append(pos.tolist())
        
        # Ensure times are strictly increasing and unique
        times = np.array(times)
        positions = np.array(positions)
        
        # Remove any duplicate times (keep first occurrence)
        unique_indices = np.unique(times, return_index=True)[1]
        times = times[unique_indices]
        positions = positions[unique_indices]
        
        return Trajectory(times.tolist(), positions.tolist())
    
    @staticmethod
    def dvd_bounce_trajectory(duration: float, speed: float = 0.1, num_points: int = 500) -> Trajectory:
        """
        Generate a DVD logo-style bouncing trajectory in 3D space.
        Bounces off workspace boundaries with random initial direction.
        
        Args:
            duration: Duration of the trajectory in seconds
            speed: Speed of movement in m/s
            num_points: Number of points to generate
        """
        import random
        
        # Get workspace boundaries with safety padding (to avoid runtime conflicts)
        PADDING = config.SAFETY_PADDING
        x_min = config.POSITION_LIMITS['x_min'] + PADDING
        x_max = config.POSITION_LIMITS['x_max'] - PADDING
        y_min = config.POSITION_LIMITS['y_min'] + PADDING
        y_max = config.POSITION_LIMITS['y_max'] - PADDING
        z_min = config.POSITION_LIMITS['z_min'] + PADDING
        z_max = config.POSITION_LIMITS['z_max'] - PADDING
        
        # Start from home position
        current_pos = np.array(config.HOME_POSITION)
        
        # Random initial direction (normalized)
        direction = np.array([
            random.uniform(-1, 1),
            random.uniform(-1, 1),
            random.uniform(-1, 1)
        ])
        direction = direction / np.linalg.norm(direction)
        
        # Time step
        dt = duration / num_points
        
        times = []
        positions = []
        
        for i in range(num_points):
            t = i * dt
            times.append(t)
            positions.append(current_pos.copy())
            
            # Calculate next position
            next_pos = current_pos + direction * speed * dt
            
            # Check for boundary collisions
            bounced = False
            
            # X boundary check
            if next_pos[0] <= x_min or next_pos[0] >= x_max:
                direction[0] = -direction[0]  # Reverse X direction
                bounced = True
            
            # Y boundary check
            if next_pos[1] <= y_min or next_pos[1] >= y_max:
                direction[1] = -direction[1]  # Reverse Y direction
                bounced = True
            
            # Z boundary check
            if next_pos[2] <= z_min or next_pos[2] >= z_max:
                direction[2] = -direction[2]  # Reverse Z direction
                bounced = True
            
            # If bounced, recalculate next position
            if bounced:
                next_pos = current_pos + direction * speed * dt
            
            # Ensure position stays within bounds
            next_pos[0] = np.clip(next_pos[0], x_min, x_max)
            next_pos[1] = np.clip(next_pos[1], y_min, y_max)
            next_pos[2] = np.clip(next_pos[2], z_min, z_max)
            
            current_pos = next_pos
        
        # Add return to home at the end
        home_return_duration = 2.0  # 2 seconds to return home
        home_return_points = int(home_return_duration / dt)
        
        for i in range(home_return_points):
            t = duration + i * dt
            times.append(t)
            
            # Linear interpolation back to home
            alpha = i / home_return_points
            pos = current_pos * (1 - alpha) + np.array(config.HOME_POSITION) * alpha
            positions.append(pos)
        
        return Trajectory(times, positions)
    
    @staticmethod
    def infinity_trajectory(center: List[float], width: float, height: float,
                           duration: float, num_points: int = 200) -> Trajectory:
        """
        Generate an infinity (∞) shape trajectory.
        
        Args:
            center: Center point of the infinity shape [x, y, z]
            width: Width of the infinity shape (horizontal size)
            height: Height of the infinity shape (vertical size)
            duration: Duration of the trajectory in seconds
            num_points: Number of points to generate
        """
        times = np.linspace(0, duration, num_points)
        positions = []
        
        for t in times:
            # Parameterize infinity shape using parametric equations
            # Use t/duration to go from 0 to 2π
            angle = 2 * np.pi * t / duration
            
            # Infinity shape parametric equations
            # x = a * cos(t) / (1 + sin²(t))
            # y = a * sin(t) * cos(t) / (1 + sin²(t))
            # where a controls the size
            
            sin_t = np.sin(angle)
            cos_t = np.cos(angle)
            denom = 1 + sin_t**2
            
            # Scale by width and height
            x = center[0] + (width/2) * cos_t / denom
            y = center[1] + (height/2) * sin_t * cos_t / denom
            z = center[2]
            
            positions.append([x, y, z])
        
        return Trajectory(times.tolist(), positions)
    
    @staticmethod
    def orientation_test_trajectory(duration: float = 10.0, num_points: int = 100) -> Trajectory:
        """
        Generate a trajectory that tests orientation changes while staying at home position.
        Changes rx first, then ry, then returns to neutral.
        
        Args:
            duration: Duration of the trajectory in seconds
            num_points: Number of points to generate
        """
        import config
        
        # Stay at home position throughout
        home_position = config.HOME_POSITION
        neutral_orientation = config.NEUTRAL_ORIENTATION
        
        # Define orientation waypoints
        # Phase 1: Neutral → rx+ → rx- → neutral (0-4s)
        # Phase 2: Neutral → ry+ → ry- → neutral (4-8s)
        # Phase 3: Return to neutral (8-10s)
        
        times = []
        positions = []
        orientations = []
        
        # Phase 1: rx changes (0-4s)
        phase1_duration = 4.0
        phase1_points = int(num_points * 0.4)
        
        for i in range(phase1_points):
            t = i * phase1_duration / phase1_points
            times.append(t)
            positions.append(home_position)
            
            # rx changes: neutral → +20° → -20° → neutral
            if t < phase1_duration / 3:
                # 0 to 1/3: neutral to rx+
                alpha = t / (phase1_duration / 3)
                rx = neutral_orientation[0] + alpha * 0.349  # +20°
                ry = neutral_orientation[1]
                rz = neutral_orientation[2]
            elif t < 2 * phase1_duration / 3:
                # 1/3 to 2/3: rx+ to rx-
                alpha = (t - phase1_duration / 3) / (phase1_duration / 3)
                rx = neutral_orientation[0] + 0.349 - alpha * 2 * 0.349  # +20° to -20°
                ry = neutral_orientation[1]
                rz = neutral_orientation[2]
            else:
                # 2/3 to 1: rx- to neutral
                alpha = (t - 2 * phase1_duration / 3) / (phase1_duration / 3)
                rx = neutral_orientation[0] - 0.349 + alpha * 0.349  # -20° to neutral
                ry = neutral_orientation[1]
                rz = neutral_orientation[2]
            
            orientations.append([rx, ry, rz])
        
        # Phase 2: ry changes (4-8s)
        phase2_duration = 4.0
        phase2_points = int(num_points * 0.4)
        
        for i in range(phase2_points):
            t = phase1_duration + i * phase2_duration / phase2_points
            times.append(t)
            positions.append(home_position)
            
            # ry changes: neutral → +20° → -20° → neutral
            if t < phase1_duration + phase2_duration / 3:
                # 4 to 4+1/3: neutral to ry+
                alpha = (t - phase1_duration) / (phase2_duration / 3)
                rx = neutral_orientation[0]
                ry = neutral_orientation[1] + alpha * 0.349  # +20°
                rz = neutral_orientation[2]
            elif t < phase1_duration + 2 * phase2_duration / 3:
                # 4+1/3 to 4+2/3: ry+ to ry-
                alpha = (t - (phase1_duration + phase2_duration / 3)) / (phase2_duration / 3)
                rx = neutral_orientation[0]
                ry = neutral_orientation[1] + 0.349 - alpha * 2 * 0.349  # +20° to -20°
                rz = neutral_orientation[2]
            else:
                # 4+2/3 to 5: ry- to neutral
                alpha = (t - (phase1_duration + 2 * phase2_duration / 3)) / (phase2_duration / 3)
                rx = neutral_orientation[0]
                ry = neutral_orientation[1] - 0.349 + alpha * 0.349  # -20° to neutral
                rz = neutral_orientation[2]
            
            orientations.append([rx, ry, rz])
        
        # Phase 3: Return to neutral (8-10s)
        phase3_duration = 2.0
        phase3_points = int(num_points * 0.2)
        
        for i in range(phase3_points):
            t = phase1_duration + phase2_duration + i * phase3_duration / phase3_points
            times.append(t)
            positions.append(home_position)
            orientations.append(neutral_orientation)  # Stay at neutral
        
        return Trajectory(times, positions, orientations)
    
    @staticmethod
    def ry_test_trajectory(duration: float = 5.0, num_points: int = 100) -> Trajectory:
        """
        Generate a simple trajectory that only moves ry (pitch) back and forth.
        Stays at home position, only changes ry from -20° to +20° and back.
        
        Args:
            duration: Duration of the trajectory in seconds
            num_points: Number of points to generate
        """
        import config
        
        # Stay at home position throughout
        home_position = config.HOME_POSITION
        neutral_orientation = config.NEUTRAL_ORIENTATION
        
        times = []
        positions = []
        orientations = []
        
        for i in range(num_points):
            t = i * duration / num_points
            times.append(t)
            positions.append(home_position)
            
            # Simple sine wave for ry: -20° to +20° and back
            ry_amplitude = 0.349  # ±20 degrees
            ry_frequency = 2 * np.pi / duration  # One complete cycle
            ry = neutral_orientation[1] + ry_amplitude * np.sin(ry_frequency * t)
            
            # Keep rx and rz at neutral
            rx = neutral_orientation[0]
            rz = neutral_orientation[2]
            
            orientations.append([rx, ry, rz])
        
        return Trajectory(times, positions, orientations)
    
    @staticmethod
    def rx_test_trajectory(duration: float = 5.0, num_points: int = 100) -> Trajectory:
        """
        Generate a simple trajectory that only moves rx (roll) back and forth.
        Stays at home position, only changes rx from -20° to +20° and back.
        
        Args:
            duration: Duration of the trajectory in seconds
            num_points: Number of points to generate
        """
        import config
        
        # Stay at home position throughout
        home_position = config.HOME_POSITION
        neutral_orientation = config.NEUTRAL_ORIENTATION
        
        times = []
        positions = []
        orientations = []
        
        for i in range(num_points):
            t = i * duration / num_points
            times.append(t)
            positions.append(home_position)
            
            # Simple sine wave for rx: -20° to +20° and back
            rx_amplitude = 0.349  # ±20 degrees
            rx_frequency = 2 * np.pi / duration  # One complete cycle
            rx = neutral_orientation[0] + rx_amplitude * np.sin(rx_frequency * t)
            
            # Keep ry and rz at neutral
            ry = neutral_orientation[1]
            rz = neutral_orientation[2]
            
            orientations.append([rx, ry, rz])
        
        return Trajectory(times, positions, orientations)
    
    @staticmethod
    def orientation_circle_trajectory(duration: float = 10.0, num_points: int = 100) -> Trajectory:
        """
        Generate a trajectory that changes orientation in a circular pattern.
        Position stays fixed at home, but orientation traces a circle in rx-ry space.
        
        Args:
            duration: Duration of the trajectory in seconds
            num_points: Number of points to generate
        """
        import config
        
        # Stay at home position throughout
        home_position = config.HOME_POSITION
        neutral_orientation = config.NEUTRAL_ORIENTATION
        
        times = []
        positions = []
        orientations = []
        
        for i in range(num_points):
            t = i * duration / num_points
            times.append(t)
            positions.append(home_position)
            
            # Circular motion in rx-ry space
            # One complete circle over the duration
            angle = 2 * np.pi * t / duration
            
            # Amplitude for rx and ry (within ±20° limits)
            rx_amplitude = 0.349  # ±20 degrees
            ry_amplitude = 0.349  # ±20 degrees
            
            # Circular pattern: rx and ry trace a circle
            rx = neutral_orientation[0] + rx_amplitude * np.cos(angle)
            ry = neutral_orientation[1] + ry_amplitude * np.sin(angle)
            rz = neutral_orientation[2]  # Keep rz fixed
            
            orientations.append([rx, ry, rz])
        
        return Trajectory(times, positions, orientations)
    
    @staticmethod
    def rz_test_trajectory(duration: float = 10.0, num_points: int = 100) -> Trajectory:
        """
        Generate a trajectory that only moves rz (yaw) from -π to -π/2 and back.
        Stays at home position, only changes rz to test Rz control.
        
        Args:
            duration: Duration of the trajectory in seconds
            num_points: Number of points to generate
        """
        import config
        
        # Stay at home position throughout
        home_position = config.HOME_POSITION
        neutral_orientation = config.NEUTRAL_ORIENTATION
        
        times = []
        positions = []
        orientations = []
        
        for i in range(num_points):
            t = i * duration / num_points
            times.append(t)
            positions.append(home_position)
            
            # Simple sine wave for rz: 3π/4 to 5π/4 and back (processed coordinates)
            rz_amplitude = np.pi/4  # ±45 degrees (from 3π/4 to 5π/4)
            rz_frequency = 2 * np.pi / duration  # One complete cycle
            rz = neutral_orientation[2] + rz_amplitude * np.sin(rz_frequency * t)
            
            # Keep rx and ry at neutral
            rx = neutral_orientation[0]
            ry = neutral_orientation[1]
            
            orientations.append([rx, ry, rz])
        
        return Trajectory(times, positions, orientations)