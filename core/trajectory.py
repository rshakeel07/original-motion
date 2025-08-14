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
                 orientations: Optional[List[List[float]]] = None,
                 speed_limit: float = None):
        """
        Initialize trajectory with waypoints.
        
        Args:
            times: List of time points (seconds)
            positions: List of [x, y, z] positions
            orientations: Optional list of [roll, pitch, yaw] orientations
            speed_limit: Maximum allowed velocity in m/s (if None, no limit enforced)
        """
        self.times = np.array(times)
        self.positions = np.array(positions)
        self.orientations = np.array(orientations) if orientations else None
        self.speed_limit = speed_limit
        
        # If speed limit is specified, enforce it by re-timing the trajectory
        # Use DESIRED limits for trajectory planning (conservative)
        if speed_limit is not None:
            # Use desired limits for planning to ensure smooth paths
            planning_speed_limit = speed_limit or config.DESIRED_MAX_VELOCITY[0]
            self.times, self.positions, self.orientations = self._enforce_speed_limit(
                self.times, self.positions, self.orientations, planning_speed_limit
            )
        
        # Create splines for position
        self.position_spline = CubicSpline(self.times, self.positions, axis=0)
        self.velocity_spline = self.position_spline.derivative()
        
        # Create splines for orientation if provided
        if self.orientations is not None:
            self.orientation_spline = CubicSpline(self.times, self.orientations, axis=0)
            self.angular_velocity_spline = self.orientation_spline.derivative()
        
        self.duration = self.times[-1] - self.times[0]
    
    def _enforce_speed_limit(self, times: np.ndarray, positions: np.ndarray, 
                            orientations: Optional[np.ndarray], speed_limit: float) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        Enforce speed limit by re-timing the trajectory.
        
        Args:
            times: Original time array
            positions: Position array
            orientations: Orientation array (optional)
            speed_limit: Maximum allowed velocity in m/s
            
        Returns:
            Tuple of (new_times, new_positions, new_orientations)
        """
        # Create temporary spline to compute velocities
        temp_spline = CubicSpline(times, positions, axis=0)
        temp_velocity_spline = temp_spline.derivative()
        
        # Sample velocities at high frequency to find violations
        sample_times = np.linspace(times[0], times[-1], len(times) * 10)
        velocities = temp_velocity_spline(sample_times)
        speeds = np.linalg.norm(velocities, axis=1)
        
        # Find where speed limit is exceeded
        violations = speeds > speed_limit
        
        if not np.any(violations):
            # No violations, return original trajectory
            return times, positions, orientations
        
        print(f"⚠️  Speed limit {speed_limit} m/s exceeded. Re-timing trajectory...")
        
        # Compute new timing that respects speed limit
        new_times = [times[0]]
        new_positions = [positions[0]]
        new_orientations = [orientations[0]] if orientations is not None else None
        
        current_time = times[0]
        current_pos = positions[0]
        
        # Step through trajectory with velocity-constrained timing
        for i in range(1, len(times)):
            target_pos = positions[i]
            target_time = times[i]
            
            # Calculate distance to next waypoint
            distance = np.linalg.norm(target_pos - current_pos)
            
            # Calculate minimum time needed to reach next waypoint at speed limit
            min_time_needed = distance / speed_limit
            
            # Use the larger of: original time difference or minimum time needed
            time_step = max(target_time - times[i-1], min_time_needed)
            
            # Add intermediate points if needed to respect speed limit
            if time_step > min_time_needed:
                # We can move faster than speed limit, add intermediate points
                num_intermediate = max(1, int(time_step / min_time_needed))
                for j in range(1, num_intermediate):
                    alpha = j / num_intermediate
                    interp_pos = current_pos + alpha * (target_pos - current_pos)
                    interp_time = current_time + alpha * time_step
                    
                    new_times.append(interp_time)
                    new_positions.append(interp_pos)
                    
                    if orientations is not None:
                        interp_orient = orientations[i-1] + alpha * (orientations[i] - orientations[i-1])
                        new_orientations.append(interp_orient)
            
            # Add the target waypoint
            current_time += time_step
            new_times.append(current_time)
            new_positions.append(target_pos)
            
            if orientations is not None:
                new_orientations.append(orientations[i])
            
            current_pos = target_pos
        
        # Convert to numpy arrays
        new_times = np.array(new_times)
        new_positions = np.array(new_positions)
        new_orientations = np.array(new_orientations) if new_orientations else None
        
        print(f"✅ Trajectory re-timed: {len(times)} → {len(new_times)} points")
        print(f"   New duration: {new_times[-1] - new_times[0]:.2f}s (was {times[-1] - times[0]:.2f}s)")
        
        return new_times, new_positions, new_orientations
    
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
                       duration: float, num_points: int = 50, speed_limit: float = None) -> Trajectory:
        """Generate a straight line trajectory."""
        times = np.linspace(0, duration, num_points)
        positions = []
        
        for t in times:
            alpha = t / duration
            pos = np.array(start_pos) * (1 - alpha) + np.array(end_pos) * alpha
            positions.append(pos.tolist())
        
        return Trajectory(times.tolist(), positions, speed_limit=speed_limit)
    
    @staticmethod
    def circle_trajectory(center: List[float], radius: float, 
                         duration: float, num_points: int = 100, speed_limit: float = None) -> Trajectory:
        """Generate a circular trajectory."""
        times = np.linspace(0, duration, num_points)
        positions = []
        
        for t in times:
            angle = 2 * np.pi * t / duration
            x = center[0] + radius * np.cos(angle)
            y = center[1] + radius * np.sin(angle)
            z = center[2]
            positions.append([x, y, z])
        
        return Trajectory(times.tolist(), positions, speed_limit=speed_limit)
    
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
    
    @staticmethod
    def realistic_kuka_movement(waypoints: List[List[float]] = None, 
                               acceleration_profile: str = "smooth",
                               num_points: int = 200,
                               return_home: bool = True,
                               num_waypoints: int = 5,
                               roughness: float = 0.0,
                               speed_factor: float = 1.0,
                               speed_limit: float = 0.1,
                               orientation_change_interval: int = 0,
                               desired_speed_limit: float = None,
                               desired_accel_limit: float = None) -> Trajectory:
        """
        Generate a realistic KUKA movement trajectory between multiple waypoints.
        Simulates different acceleration profiles and motion characteristics.
        
        Args:
            waypoints: List of [x, y, z] positions to visit (if None, generates random waypoints)
            acceleration_profile: Motion profile type ("smooth", "jerky", "stop_go")
            num_points: Number of trajectory points to generate
            return_home: Whether to return to home position after visiting all waypoints
            num_waypoints: Number of random waypoints to generate (if waypoints is None)
            roughness: Control for movement roughness (0.0 = smooth, 1.0 = very rough)
            speed_factor: Speed multiplier (1.0 = normal, 0.5 = slow, 2.0 = fast)
            speed_limit: Maximum velocity in m/s (0.05 = slow, 0.1 = normal, 0.2 = fast)
            orientation_change_interval: Change rx/ry orientation every N waypoints (0 = no change)
        """
        import config
        
        # Generate random waypoints if none provided
        if waypoints is None:
            waypoints = TrajectoryGenerator._generate_random_waypoints(num_waypoints)
        
        # Add home position at the end if requested
        if return_home:
            waypoints = waypoints + [config.HOME_POSITION]
        
        # Generate orientations for each waypoint
        orientations_list = TrajectoryGenerator._generate_orientations_for_waypoints(
            len(waypoints), orientation_change_interval
        )
        
        # Calculate total distance for time allocation
        total_distance = 0
        for i in range(len(waypoints) - 1):
            start = np.array(waypoints[i])
            end = np.array(waypoints[i + 1])
            total_distance += np.linalg.norm(end - start)
        
        # Calculate duration based on DESIRED speed limit for smooth planning
        # Use desired limits for trajectory generation (conservative)
        if desired_speed_limit is not None:
            # Use dual limits desired speed limit
            planning_speed_limit = desired_speed_limit
        else:
            # Fall back to regular speed_limit or config default
            planning_speed_limit = speed_limit or config.DESIRED_MAX_VELOCITY[0]
        
        print(f"🔍 DEBUG: In realistic_kuka_movement:")
        print(f"   Received speed_limit: {speed_limit:.3f} m/s")
        print(f"   Received desired_speed_limit: {desired_speed_limit:.3f} m/s")
        print(f"   Using planning_speed_limit: {planning_speed_limit:.3f} m/s")
        
        target_duration = total_distance / planning_speed_limit
        duration = max(target_duration, 5.0)  # Minimum 5 seconds
        
        # Apply speed factor to duration
        duration = duration / speed_factor
        
        print(f"📐 Trajectory planning with DESIRED limits:")
        print(f"   Planning speed limit: {planning_speed_limit:.3f} m/s")
        if desired_accel_limit is not None:
            print(f"   Desired acceleration limit: {desired_accel_limit:.3f} m/s²")
        else:
            print(f"   Desired acceleration limit: {config.DESIRED_MAX_ACCELERATION[0]:.3f} m/s²")
        print(f"   Target duration: {target_duration:.1f}s")
        print(f"   Final duration: {duration:.1f}s")
        
        times = []
        positions = []
        orientations = []
        
        # Generate trajectory based on acceleration profile
        if acceleration_profile == "smooth":
            # Smooth motion with continuous acceleration
            times = np.linspace(0, duration, num_points)
            
            for t in times:
                # Parameterize through waypoints
                segment_progress = t / duration
                segment_idx = int(segment_progress * (len(waypoints) - 1))
                segment_t = (segment_progress * (len(waypoints) - 1)) - segment_idx
                
                if segment_idx >= len(waypoints) - 1:
                    pos = waypoints[-1]
                    orientation = orientations_list[-1]
                else:
                    start_pos = np.array(waypoints[segment_idx])
                    end_pos = np.array(waypoints[segment_idx + 1])
                    start_orientation = np.array(orientations_list[segment_idx])
                    end_orientation = np.array(orientations_list[segment_idx + 1])
                    
                    # Enhanced smooth interpolation with proper acceleration ramps
                    # Use 5th order polynomial for smoother acceleration/deceleration
                    # This ensures velocity and acceleration are continuous at waypoints
                    smooth_t = 10 * segment_t**3 - 15 * segment_t**4 + 6 * segment_t**5
                    
                    # Add roughness if specified (but keep it subtle)
                    if roughness > 0:
                        roughness_offset = roughness * 0.005 * np.sin(10 * segment_t) * np.exp(-8 * (segment_t - 0.5)**2)
                        smooth_t = np.clip(smooth_t + roughness_offset, 0, 1)
                    
                    pos = start_pos + smooth_t * (end_pos - start_pos)
                    orientation = start_orientation + smooth_t * (end_orientation - start_orientation)
                
                positions.append(pos.tolist() if hasattr(pos, 'tolist') else pos)
                orientations.append(orientation.tolist() if hasattr(orientation, 'tolist') else orientation)
        
        elif acceleration_profile == "ultra_smooth":
            # Ultra-smooth motion with minimal acceleration changes
            times = np.linspace(0, duration, num_points)
            
            for t in times:
                # Parameterize through waypoints
                segment_progress = t / duration
                segment_idx = int(segment_progress * (len(waypoints) - 1))
                segment_t = (segment_progress * (len(waypoints) - 1)) - segment_idx
                
                if segment_idx >= len(waypoints) - 1:
                    pos = waypoints[-1]
                    orientation = orientations_list[-1]
                else:
                    start_pos = np.array(waypoints[segment_idx])
                    end_pos = np.array(waypoints[segment_idx + 1])
                    start_orientation = np.array(orientations_list[segment_idx])
                    end_orientation = np.array(orientations_list[segment_idx + 1])
                    
                    # Ultra-smooth 7th order polynomial for minimal acceleration changes
                    # This creates the smoothest possible motion with continuous derivatives
                    ultra_smooth_t = (35 * segment_t**4 - 84 * segment_t**5 + 70 * segment_t**6 - 20 * segment_t**7)
                    
                    pos = start_pos + ultra_smooth_t * (end_pos - start_pos)
                    orientation = start_orientation + ultra_smooth_t * (end_orientation - start_orientation)
                
                positions.append(pos.tolist() if hasattr(pos, 'tolist') else pos)
                orientations.append(orientation.tolist() if hasattr(pos, 'tolist') else orientation)
        
        elif acceleration_profile == "jerky":
            # Jerky motion with sudden direction changes
            times = np.linspace(0, duration, num_points)
            
            for t in times:
                # Parameterize through waypoints
                segment_progress = t / duration
                segment_idx = int(segment_progress * (len(waypoints) - 1))
                segment_t = (segment_progress * (len(waypoints) - 1)) - segment_idx
                
                if segment_idx >= len(waypoints) - 1:
                    pos = waypoints[-1]
                    orientation = orientations_list[-1]
                else:
                    start_pos = np.array(waypoints[segment_idx])
                    end_pos = np.array(waypoints[segment_idx + 1])
                    start_orientation = np.array(orientations_list[segment_idx])
                    end_orientation = np.array(orientations_list[segment_idx + 1])
                    
                    # Jerky interpolation with sudden changes
                    # Add some randomness to make it more realistic
                    jerky_t = segment_t + (0.1 + roughness * 0.2) * np.sin(20 * segment_t) * np.exp(-5 * (segment_t - 0.5)**2)
                    jerky_t = np.clip(jerky_t, 0, 1)
                    pos = start_pos + jerky_t * (end_pos - start_pos)
                    orientation = start_orientation + jerky_t * (end_orientation - start_orientation)
                
                positions.append(pos.tolist() if hasattr(pos, 'tolist') else pos)
                orientations.append(orientation.tolist() if hasattr(orientation, 'tolist') else orientation)
        
        elif acceleration_profile == "stop_go":
            # Stop-and-go motion with pauses at waypoints
            # Simplified approach to avoid time sequence issues
            times = np.linspace(0, duration, num_points)
            
            for t in times:
                # Parameterize through waypoints
                segment_progress = t / duration
                segment_idx = int(segment_progress * (len(waypoints) - 1))
                segment_t = (segment_progress * (len(waypoints) - 1)) - segment_idx
                
                if segment_idx >= len(waypoints) - 1:
                    pos = waypoints[-1]
                    orientation = orientations_list[-1]
                else:
                    start_pos = np.array(waypoints[segment_idx])
                    end_pos = np.array(waypoints[segment_idx + 1])
                    start_orientation = np.array(orientations_list[segment_idx])
                    end_orientation = np.array(orientations_list[segment_idx + 1])
                    
                    # Stop-and-go interpolation with pauses
                    # Create pauses by modifying the interpolation
                    pause_zone = 0.1 + roughness * 0.1  # 10-20% of segment for pause based on roughness
                    if segment_t < pause_zone:
                        # Pause at start
                        pos = start_pos
                        orientation = start_orientation
                    elif segment_t > (1 - pause_zone):
                        # Pause at end
                        pos = end_pos
                        orientation = end_orientation
                    else:
                        # Normal movement
                        adjusted_t = (segment_t - pause_zone) / (1 - 2 * pause_zone)
                        adjusted_t = np.clip(adjusted_t, 0, 1)
                        pos = start_pos + adjusted_t * (end_pos - start_pos)
                        orientation = start_orientation + adjusted_t * (end_orientation - start_orientation)
                
                positions.append(pos.tolist() if hasattr(pos, 'tolist') else pos)
                orientations.append(orientation.tolist() if hasattr(orientation, 'tolist') else orientation)
        
        else:
            raise ValueError(f"Unknown acceleration profile: {acceleration_profile}")
        
        # Create trajectory with speed limit enforcement
        # Use desired_speed_limit for planning if available, otherwise fall back to speed_limit
        if desired_speed_limit is not None:
            # Use dual limits desired speed limit for trajectory planning (conservative)
            planning_speed_limit = desired_speed_limit
        else:
            # Fall back to regular speed_limit
            planning_speed_limit = speed_limit
        
        print(f"🎯 Creating Trajectory with planning speed limit: {planning_speed_limit:.3f} m/s")
        
        return Trajectory(times, positions, orientations, speed_limit=planning_speed_limit)
    
    @staticmethod
    def _generate_random_waypoints(num_waypoints: int) -> List[List[float]]:
        """
        Generate random waypoints within the KUKA workspace.
        Respects position limits and safety padding from config.
        
        Args:
            num_waypoints: Number of random waypoints to generate
            
        Returns:
            List of [x, y, z] coordinates
        """
        import config
        
        waypoints = []
        
        # Use position limits from config (already includes safety padding)
        x_bounds = [config.POSITION_LIMITS['x_min'], config.POSITION_LIMITS['x_max']]
        y_bounds = [config.POSITION_LIMITS['y_min'], config.POSITION_LIMITS['y_max']]
        z_bounds = [config.POSITION_LIMITS['z_min'], config.POSITION_LIMITS['z_max']]
        
        print(f"📐 Generating {num_waypoints} random waypoints within bounds:")
        print(f"   X: [{x_bounds[0]:.3f}, {x_bounds[1]:.3f}]")
        print(f"   Y: [{y_bounds[0]:.3f}, {y_bounds[1]:.3f}]")
        print(f"   Z: [{z_bounds[0]:.3f}, {z_bounds[1]:.3f}]")
        
        for i in range(num_waypoints):
            x = np.random.uniform(x_bounds[0], x_bounds[1])
            y = np.random.uniform(y_bounds[0], y_bounds[1])
            z = np.random.uniform(z_bounds[0], z_bounds[1])
            waypoints.append([x, y, z])
            print(f"   Waypoint {i+1}: [{x:.3f}, {y:.3f}, {z:.3f}]")
        
        return waypoints
    
    @staticmethod
    def _generate_orientations_for_waypoints(num_waypoints: int, change_interval: int) -> List[List[float]]:
        """
        Generate orientations for waypoints with changes every N waypoints.
        
        Args:
            num_waypoints: Number of waypoints
            change_interval: Change orientation every N waypoints (0 = no change)
            
        Returns:
            List of [rx, ry, rz] orientations
        """
        import config
        
        orientations = []
        
        if change_interval == 0:
            # No orientation changes - use neutral for all waypoints
            for _ in range(num_waypoints):
                orientations.append(config.NEUTRAL_ORIENTATION.tolist())
            return orientations
        
        # Keep rz at neutral (processed)
        rz_neutral = config.NEUTRAL_ORIENTATION[2]
        
        # Get orientation limits from config
        rx_min, rx_max = config.ORIENTATION_LIMITS['rx_min'], config.ORIENTATION_LIMITS['rx_max']
        ry_min, ry_max = config.ORIENTATION_LIMITS['ry_min'], config.ORIENTATION_LIMITS['ry_max']
        
        for i in range(num_waypoints):
            if i == 0 or i == num_waypoints - 1:
                # Start and end with neutral orientation
                orientations.append(config.NEUTRAL_ORIENTATION.tolist())
            elif change_interval > 0 and i % change_interval == 0:
                # Change orientation every N waypoints - generate random within limits
                rx = np.random.uniform(rx_min, rx_max)
                ry = np.random.uniform(ry_min, ry_max)
                orientations.append([rx, ry, rz_neutral])
            else:
                # Keep previous orientation
                orientations.append(orientations[-1] if orientations else config.NEUTRAL_ORIENTATION.tolist())
        
        return orientations