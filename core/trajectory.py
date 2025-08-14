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
    """Utility class for generating realistic KUKA movement trajectories."""
    
    @staticmethod
    def realistic_kuka_movement(waypoints: List[List[float]] = None, 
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
        Uses simple linear interpolation between waypoints.
        
        Args:
            waypoints: List of [x, y, z] positions to visit (if None, generates random waypoints)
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
        if desired_speed_limit is not None:
        print(f"   Received desired_speed_limit: {desired_speed_limit:.3f} m/s")
        else:
            print(f"   Received desired_speed_limit: None")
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
        
        # Generate trajectory with simple linear interpolation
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
                    
                # Simple linear interpolation
                pos = start_pos + segment_t * (end_pos - start_pos)
                orientation = start_orientation + segment_t * (end_orientation - start_orientation)
                
                positions.append(pos.tolist() if hasattr(pos, 'tolist') else pos)
                orientations.append(orientation.tolist() if hasattr(orientation, 'tolist') else orientation)
        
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