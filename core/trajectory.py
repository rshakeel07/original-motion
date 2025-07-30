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