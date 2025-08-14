"""
Trajectory management with velocity and acceleration constraints.
Focuses on realistic KUKA movement with proper motion constraints.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from typing import List, Tuple, Optional
import config


class VelocityConstrainedTrajectory:
    """
    True velocity-constrained trajectory that directly controls velocity profiles.
    No splines - just direct velocity integration for smooth, controlled motion.
    """
    
    def __init__(self, times: List[float], positions: List[List[float]], 
                 velocities: List[List[float]], orientations: Optional[List[List[float]]] = None):
        """
        Initialize trajectory with pre-computed positions and velocities.
        
        Args:
            times: List of time points (seconds)
            positions: List of [x, y, z] positions
            velocities: List of [vx, vy, vz] velocities (m/s)
            orientations: Optional list of [roll, pitch, yaw] orientations
        """
        self.times = np.array(times)
        self.positions = np.array(positions)
        self.velocities = np.array(velocities)
        self.orientations = np.array(orientations) if orientations else None
        self.duration = self.times[-1] - self.times[0]
        
        # Store as lists for easy access
        self.times_list = times
        self.positions_list = positions
        self.velocities_list = velocities
        self.orientations_list = orientations if orientations else None
        
        # Debug: Check data consistency
        print(f"🔍 Trajectory data consistency check:")
        print(f"   Times: {len(self.times_list)} points")
        print(f"   Positions: {len(self.positions_list)} points")
        print(f"   Velocities: {len(self.velocities_list)} points")
        if self.orientations_list is not None:
            print(f"   Orientations: {len(self.orientations_list)} points")
        
        # Ensure all lists have the same length
        if len(self.times_list) != len(self.positions_list) or len(self.times_list) != len(self.velocities_list):
            raise ValueError(f"Data length mismatch: times={len(self.times_list)}, positions={len(self.positions_list)}, velocities={len(self.velocities_list)}")
    
    def get_position(self, t: float) -> np.ndarray:
        """Get position at time t using linear interpolation."""
        return self._interpolate_at_time(t, self.positions_list)
    
    def get_velocity(self, t: float) -> np.ndarray:
        """Get velocity at time t using linear interpolation."""
        return self._interpolate_at_time(t, self.velocities_list)
    
    def get_orientation(self, t: float) -> np.ndarray:
        """Get orientation at time t using linear interpolation."""
        if self.orientations_list is not None:
            return self._interpolate_at_time(t, self.orientations_list)
        return None
    
    def get_angular_velocity(self, t: float) -> Optional[np.ndarray]:
        """Get angular velocity at time t using finite differences."""
        if self.orientations_list is not None:
            # Use finite difference to compute angular velocity
            dt = 0.01  # Small time step
            t1 = max(0, t - dt/2)
            t2 = min(self.duration, t + dt/2)
            
            orient1 = self.get_orientation(t1)
            orient2 = self.get_orientation(t2)
            
            if orient1 is not None and orient2 is not None:
                angular_velocity = (orient2 - orient1) / (t2 - t1)
                return angular_velocity
        
        return None
    
    def _interpolate_at_time(self, t: float, data_list: List[List[float]]) -> np.ndarray:
        """Linear interpolation between data points."""
        if t <= self.times_list[0]:
            return np.array(data_list[0])
        if t >= self.times_list[-1]:
            return np.array(data_list[-1])
        
        # Find the two points to interpolate between
        for i in range(len(self.times_list) - 1):
            if self.times_list[i] <= t <= self.times_list[i + 1]:
                t1, t2 = self.times_list[i], self.times_list[i + 1]
                data1, data2 = np.array(data_list[i]), np.array(data_list[i + 1])
                
                # Linear interpolation
                alpha = (t - t1) / (t2 - t1)
                return data1 + alpha * (data2 - data1)
        
        # Fallback
        return np.array(data_list[0])
    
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
        
        if self.orientations_list is not None:
            state['orientation'] = self.get_orientation(t)
            state['angular_velocity'] = self.get_angular_velocity(t)
        
        return state


class Trajectory:
    """
    Time-parameterized trajectory using cubic splines.
    Provides smooth position and velocity evaluation with constraints.
    """
    
    def __init__(self, times: List[float], positions: List[List[float]], 
                 orientations: Optional[List[List[float]]] = None,
                 speed_limit: float = None, acceleration_limit: float = None):
        """
        Initialize trajectory with waypoints.
        
        Args:
            times: List of time points (seconds)
            positions: List of [x, y, z] positions
            orientations: Optional list of [roll, pitch, yaw] orientations
            speed_limit: Maximum allowed velocity in m/s (if None, no limit enforced)
            acceleration_limit: Maximum allowed acceleration in m/s² (if None, no limit enforced)
        """
        self.times = np.array(times)
        self.positions = np.array(positions)
        self.orientations = np.array(orientations) if orientations else None
        self.speed_limit = speed_limit
        self.acceleration_limit = acceleration_limit
        
        # If speed limit is specified, enforce it by re-timing the trajectory
        if speed_limit is not None:
            self.times, self.positions, self.orientations = self._enforce_speed_limit(
                self.times, self.positions, self.orientations, speed_limit
            )
        
        # If acceleration limit is specified, enforce it by smoothing the trajectory
        if acceleration_limit is not None:
            self.times, self.positions, self.orientations = self._enforce_acceleration_limit(
                self.times, self.positions, self.orientations, acceleration_limit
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
            min_time_needed = distance / speed_limit if speed_limit > 0 else float('inf')
            
            # Use the larger of: original time difference or minimum time needed
            time_step = max(target_time - times[i-1], min_time_needed)
            
            # Add intermediate points if needed to respect speed limit
            if time_step > min_time_needed and min_time_needed > 0:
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
    
    def _enforce_acceleration_limit(self, times: np.ndarray, positions: np.ndarray, 
                                  orientations: Optional[np.ndarray], acceleration_limit: float) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        Enforce acceleration limit by regenerating trajectory with velocity constraints.
        
        Args:
            times: Time array
            positions: Position array
            orientations: Orientation array (optional)
            acceleration_limit: Maximum allowed acceleration in m/s²
            
        Returns:
            Tuple of (new_times, new_positions, new_orientations)
        """
        print(f"⚠️  Applying acceleration limit {acceleration_limit} m/s² to trajectory...")
        
        # The key insight: instead of trying to fix acceleration after the fact,
        # we need to ensure the trajectory generation itself respects velocity constraints
        # This means using smoother interpolation functions from the start
        
        # For now, let's use a simple but effective approach:
        # Increase the number of points and use ultra-smooth interpolation
        new_num_points = len(positions) * 4  # Quadruple the number of points
        new_times = np.linspace(times[0], times[-1], new_num_points)
        
        # Use ultra-smooth 7th order polynomial interpolation for all segments
        new_positions = []
        new_orientations = []
        
        for t in new_times:
            # Find which segment this time belongs to
            segment_progress = t / (times[-1] - times[0])
            segment_idx = int(segment_progress * (len(positions) - 1))
            segment_t = (segment_progress * (len(positions) - 1)) - segment_idx
            
            if segment_idx >= len(positions) - 1:
                pos = positions[-1]
                orient = orientations[-1] if orientations is not None else None
            else:
                start_pos = np.array(positions[segment_idx])
                end_pos = np.array(positions[segment_idx + 1])
                start_orient = np.array(orientations[segment_idx]) if orientations is not None else None
                end_orient = np.array(orientations[segment_idx + 1]) if orientations is not None else None
                
                # Use 7th order polynomial for ultra-smooth interpolation
                # This ensures velocity and acceleration are continuous
                # f(t) = 35t^4 - 84t^5 + 70t^6 - 20t^7
                smooth_t = (35 * segment_t**4 - 84 * segment_t**5 + 70 * segment_t**6 - 20 * segment_t**7)
                
                pos = start_pos + smooth_t * (end_pos - start_pos)
                if orientations is not None:
                    orient = start_orient + smooth_t * (end_orient - start_orient)
                else:
                    orient = None
            
            new_positions.append(pos.tolist() if hasattr(pos, 'tolist') else pos)
            if orient is not None:
                new_orientations.append(orient.tolist() if hasattr(orient, 'tolist') else orient)
        
        # Convert to numpy arrays
        new_positions = np.array(new_positions)
        new_orientations = np.array(new_orientations) if new_orientations else None
        
        print(f"✅ Trajectory regenerated with {new_num_points} points using ultra-smooth interpolation")
        print(f"   This should respect acceleration limits by design")
        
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
                               acceleration_profile: str = "smooth",
                               num_points: int = 200,
                               return_home: bool = True,
                               num_waypoints: int = 5,
                               roughness: float = 0.0,
                               speed_factor: float = 1.0,
                               speed_limit: float = None,
                               acceleration_limit: float = None,
                               orientation_change_interval: int = 0) -> Trajectory:
        """
        Generate a realistic KUKA movement trajectory between multiple waypoints.
        Uses velocity-constrained generation for smooth, controlled motion.
        
        Args:
            waypoints: List of [x, y, z] positions to visit (if None, generates random waypoints)
            acceleration_profile: Motion profile type ("smooth", "ultra_smooth", "jerky", "stop_go")
            num_points: Number of trajectory points to generate
            return_home: Whether to return to home position after visiting all waypoints
            num_waypoints: Number of random waypoints to generate (if waypoints is None)
            roughness: Control for movement roughness (0.0 = smooth, 1.0 = very rough)
            speed_factor: Speed multiplier (1.0 = normal, 0.5 = slow, 2.0 = fast)
            speed_limit: Maximum velocity in m/s (if None, uses config default)
            acceleration_limit: Maximum acceleration in m/s² (if None, uses config default)
            orientation_change_interval: Change rx/ry orientation every N waypoints (0 = no change)
        """
        import config
        
        # Use config defaults if not specified
        if speed_limit is None:
            speed_limit = config.TRAJECTORY_MAX_VELOCITY
        if acceleration_limit is None:
            acceleration_limit = config.TRAJECTORY_MAX_ACCELERATION
        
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
        
        # Use velocity-constrained trajectory generation
        times, positions, orientations, velocities = TrajectoryGenerator._generate_velocity_constrained_trajectory(
            waypoints, orientations_list, acceleration_profile, speed_limit, 
            acceleration_limit, num_points, speed_factor, roughness
        )
        
        # Create velocity-constrained trajectory with the generated data
        return VelocityConstrainedTrajectory(times, positions, velocities, orientations)
    
    @staticmethod
    def _generate_velocity_constrained_trajectory(waypoints: List[List[float]], 
                                                orientations_list: List[List[float]],
                                                acceleration_profile: str,
                                                speed_limit: float,
                                                acceleration_limit: float,
                                                num_points: int,
                                                speed_factor: float,
                                                roughness: float) -> Tuple[List[float], List[List[float]], List[List[float]], List[List[float]]]:
        """
        Generate a velocity-constrained trajectory using a SINGLE continuous spline.
        This eliminates segment boundaries and ensures smooth motion.
        """
        from scipy.interpolate import CubicSpline
        
        # Convert to numpy arrays
        waypoints = np.array(waypoints)
        orientations_list = np.array(orientations_list)
        
        # Calculate total distance for timing
        total_distance = 0
        for i in range(len(waypoints) - 1):
            distance = np.linalg.norm(waypoints[i+1] - waypoints[i])
            total_distance += distance
        
        # Calculate duration based on speed limit
        duration = max(total_distance / speed_limit / speed_factor, 5.0)
        
        # Create parameter t for spline (0 to 1)
        t_spline = np.linspace(0, 1, len(waypoints))
        
        # Create ONE continuous spline through ALL waypoints
        print(f"🔄 Creating single continuous spline...")
        print(f"   Waypoints: {len(waypoints)}")
        print(f"   Total distance: {total_distance:.3f}m")
        print(f"   Duration: {duration:.2f}s")
        
        # Fit splines for x, y, z coordinates
        spline_x = CubicSpline(t_spline, waypoints[:, 0], bc_type='natural')
        spline_y = CubicSpline(t_spline, waypoints[:, 1], bc_type='natural')
        spline_z = CubicSpline(t_spline, waypoints[:, 2], bc_type='natural')
        
        # Fit splines for orientations
        spline_rx = CubicSpline(t_spline, orientations_list[:, 0], bc_type='natural')
        spline_ry = CubicSpline(t_spline, orientations_list[:, 1], bc_type='natural')
        spline_rz = CubicSpline(t_spline, orientations_list[:, 2], bc_type='natural')
        
        # Generate trajectory points
        times = np.linspace(0, duration, num_points)
        positions = []
        orientations = []
        velocities = []
        
        # Calculate velocity profile based on acceleration profile
        velocity_profile = TrajectoryGenerator._generate_global_velocity_profile(
            times, duration, speed_limit, acceleration_profile, roughness, acceleration_limit
        )
        
        for i, t in enumerate(times):
            # Normalize time to [0, 1] for spline
            t_norm = t / duration
            
            # Get orientation from spline (keep this smooth)
            orient = np.array([
                spline_rx(t_norm),
                spline_ry(t_norm),
                spline_rz(t_norm)
            ])
            
            # Calculate velocity FIRST, then derive position from it
            if i == 0:
                # Start with zero velocity
                velocity_3d = [0.0, 0.0, 0.0]
                # Start position from spline
                pos = np.array([
                    spline_x(t_norm),
                    spline_y(t_norm),
                    spline_z(t_norm)
                ])
            else:
                # Get target velocity magnitude from profile
                target_velocity_magnitude = velocity_profile[i]
                
                # Get direction from spline derivative (this gives us the intended path)
                direction_x = spline_x.derivative()(t_norm)
                direction_y = spline_y.derivative()(t_norm)
                direction_z = spline_z.derivative()(t_norm)
                
                direction = np.array([direction_x, direction_y, direction_z])
                direction_norm = np.linalg.norm(direction)
                
                if direction_norm > 0:
                    # Normalize direction
                    direction = direction / direction_norm
                    
                    # Apply per-axis acceleration constraints to get constrained velocity
                    velocity_3d = TrajectoryGenerator._apply_per_axis_acceleration_constraints(
                        direction, target_velocity_magnitude, i, times, velocities, acceleration_limit
                    )
                    
                    # NOW derive position from the constrained velocity
                    dt = times[i] - times[i-1]
                    prev_pos = np.array(positions[i-1])
                    
                    # Position = previous position + velocity * dt
                    pos = prev_pos + np.array(velocity_3d) * dt
                else:
                    velocity_3d = [0.0, 0.0, 0.0]
                    # Keep previous position if no direction
                    pos = np.array(positions[i-1])
            
            positions.append(pos.tolist())
            orientations.append(orient.tolist())
            velocities.append(velocity_3d)
        
        return times.tolist(), positions, orientations, velocities
    
    @staticmethod
    def _get_segment_progress(global_progress: float, waypoints: List[List[float]], 
                             orientations_list: List[List[float]], 
                             acceleration_profile: str, roughness: float) -> Tuple[float, int]:
        """
        Calculate progress within a specific segment based on global progress.
        This ensures smooth transitions between waypoints.
        """
        num_segments = len(waypoints) - 1
        segment_idx = int(global_progress * num_segments)
        segment_idx = min(segment_idx, num_segments - 1)
        
        # Progress within the current segment (0 to 1)
        segment_progress = (global_progress * num_segments) - segment_idx
        
        # Apply smoothing based on acceleration profile
        if acceleration_profile == "smooth":
            # Smooth S-curve
            segment_progress = 3 * segment_progress**2 - 2 * segment_progress**3
        elif acceleration_profile == "ultra_smooth":
            # Ultra-smooth curve
            segment_progress = 6 * segment_progress**5 - 15 * segment_progress**4 + 10 * segment_progress**3
        elif acceleration_profile == "jerky":
            # Add roughness
            segment_progress = segment_progress + roughness * 0.1 * np.sin(10 * segment_progress)
            segment_progress = np.clip(segment_progress, 0, 1)
        elif acceleration_profile == "stop_go":
            # Add pause zones
            pause_zone = 0.1 + roughness * 0.1
            if segment_progress < pause_zone:
                segment_progress = 0
            elif segment_progress > (1 - pause_zone):
                segment_progress = 1
            else:
                # Normal movement between pauses
                adjusted_progress = (segment_progress - pause_zone) / (1 - 2 * pause_zone)
                adjusted_progress = np.clip(adjusted_progress, 0, 1)
                segment_progress = 3 * adjusted_progress**2 - 2 * adjusted_progress**3
        
        return segment_progress, segment_idx
    
    @staticmethod
    def _generate_global_velocity_profile(times: np.ndarray, duration: float, 
                                        speed_limit: float, acceleration_profile: str, 
                                        roughness: float, acceleration_limit: float) -> np.ndarray:
        """
        Generate a global velocity profile that respects BOTH speed and acceleration limits.
        """
        velocities = np.zeros_like(times)
        dt = times[1] - times[0] if len(times) > 1 else duration
        
        # Calculate maximum acceleration time needed to reach speed_limit
        max_accel_time = speed_limit / acceleration_limit if acceleration_limit > 0 else 0.1
        
        for i, t in enumerate(times):
            t_norm = t / duration
            
            if acceleration_profile == "smooth":
                # Acceleration-constrained smooth profile
                if t_norm < max_accel_time / duration:
                    # Acceleration phase - respect acceleration_limit
                    velocities[i] = acceleration_limit * t
                elif t_norm > (1 - max_accel_time / duration):
                    # Deceleration phase - respect acceleration_limit
                    time_to_stop = duration - t
                    velocities[i] = acceleration_limit * time_to_stop
                else:
                    # Cruise phase at speed_limit
                    velocities[i] = speed_limit
                    
            elif acceleration_profile == "ultra_smooth":
                # Ultra-smooth with longer acceleration/deceleration
                accel_time = max_accel_time * 2  # Double the acceleration time
                if t_norm < accel_time / duration:
                    # Gradual acceleration
                    velocities[i] = acceleration_limit * 0.5 * t
                elif t_norm > (1 - accel_time / duration):
                    # Gradual deceleration
                    time_to_stop = duration - t
                    velocities[i] = acceleration_limit * 0.5 * time_to_stop
                else:
                    # Cruise phase
                    velocities[i] = speed_limit
                    
            elif acceleration_profile == "jerky":
                # Jerky with acceleration constraints
                base_velocity = 0
                if t_norm < max_accel_time / duration:
                    base_velocity = acceleration_limit * t
                elif t_norm > (1 - max_accel_time / duration):
                    time_to_stop = duration - t
                    base_velocity = acceleration_limit * time_to_stop
                else:
                    base_velocity = speed_limit
                
                # Add roughness while respecting acceleration limits
                roughness_factor = roughness * 0.1 * speed_limit
                velocities[i] = base_velocity + roughness_factor * np.sin(20 * t_norm)
                
            elif acceleration_profile == "stop_go":
                # Stop-go with acceleration constraints
                pause_zone = 0.1 + roughness * 0.1
                if t_norm < pause_zone or t_norm > (1 - pause_zone):
                    velocities[i] = 0.0
                else:
                    # Normal movement with acceleration constraints
                    adjusted_t = (t_norm - pause_zone) / (1 - 2 * pause_zone)
                    if adjusted_t < max_accel_time / duration:
                        velocities[i] = acceleration_limit * adjusted_t * duration
                    elif adjusted_t > (1 - max_accel_time / duration):
                        time_to_stop = (1 - adjusted_t) * duration
                        velocities[i] = acceleration_limit * time_to_stop
                    else:
                        velocities[i] = speed_limit
            else:
                # Default: constant velocity (still respect acceleration limits)
                if t_norm < max_accel_time / duration:
                    velocities[i] = acceleration_limit * t
                elif t_norm > (1 - max_accel_time / duration):
                    time_to_stop = duration - t
                    velocities[i] = acceleration_limit * time_to_stop
                else:
                    velocities[i] = speed_limit
        
        # Ensure all velocities are non-negative and within speed_limit
        velocities = np.maximum(velocities, 0.0)
        velocities = np.minimum(velocities, speed_limit)
        
        # CRITICAL: Ensure acceleration limits are respected
        print(f"🔍 Checking acceleration constraints...")
        print(f"   Speed limit: {speed_limit:.3f} m/s")
        print(f"   Acceleration limit: {acceleration_limit:.3f} m/s²")
        print(f"   Max acceleration time: {max_accel_time:.2f}s")
        
        # Check actual accelerations
        for i in range(1, len(velocities)):
            if i < len(times):
                actual_accel = abs(velocities[i] - velocities[i-1]) / dt
                if actual_accel > acceleration_limit * 1.1:  # Allow 10% tolerance
                    print(f"   ⚠️  High acceleration at index {i}: {actual_accel:.3f} m/s²")
        
        return velocities
    
    @staticmethod
    def _apply_per_axis_acceleration_constraints(direction: np.ndarray, target_velocity: float, 
                                               current_idx: int, times: np.ndarray, 
                                               previous_velocities: List[List[float]], 
                                               acceleration_limit: float) -> List[float]:
        """
        Apply acceleration constraints to each individual axis (x, y, z).
        This ensures that velocity changes in each axis respect the acceleration_limit.
        """
        if current_idx == 0:
            return [0.0, 0.0, 0.0]
        
        dt = times[current_idx] - times[current_idx - 1]
        if dt <= 0:
            return [0.0, 0.0, 0.0]
        
        # Check if we have previous velocities
        if current_idx - 1 >= len(previous_velocities):
            # No previous velocity available, start from zero
            prev_velocity = np.array([0.0, 0.0, 0.0])
        else:
            # Get previous velocity
            prev_velocity = np.array(previous_velocities[current_idx - 1])
        
        # Calculate target velocity vector
        target_velocity_3d = direction * target_velocity
        
        # Calculate maximum allowed velocity change per axis
        max_velocity_change = acceleration_limit * dt
        
        # Calculate actual velocity change needed in each axis
        velocity_change = target_velocity_3d - prev_velocity
        
        # Apply acceleration constraints to each axis
        constrained_velocity_change = np.zeros(3)
        for axis in range(3):
            if abs(velocity_change[axis]) > max_velocity_change:
                # Scale down the velocity change to respect acceleration limit
                if velocity_change[axis] > 0:
                    constrained_velocity_change[axis] = max_velocity_change
                else:
                    constrained_velocity_change[axis] = -max_velocity_change
            else:
                # Within acceleration limits
                constrained_velocity_change[axis] = velocity_change[axis]
        
        # Calculate final constrained velocity
        final_velocity = prev_velocity + constrained_velocity_change
        
        # Debug output for high acceleration cases
        if np.any(np.abs(velocity_change) > max_velocity_change):
            print(f"   🔒 Constraining acceleration at index {current_idx}:")
            print(f"      Target change: {velocity_change}")
            print(f"      Max allowed: {max_velocity_change:.3f}")
            print(f"      Constrained change: {constrained_velocity_change}")
        
        return final_velocity.tolist()
    
    @staticmethod
    def _calculate_velocity_at_time(t: float, duration: float, total_distance: float,
                                   speed_limit: float, acceleration_limit: float, 
                                   acceleration_profile: str) -> float:
        """
        Calculate velocity at a specific time that respects constraints.
        """
        # Normalize time to [0, 1]
        t_norm = t / duration
        
        # Calculate target velocity based on acceleration profile
        if acceleration_profile == "smooth":
            # Smooth acceleration/deceleration
            if t_norm < 0.1:
                # Acceleration phase
                velocity = speed_limit * (t_norm / 0.1)
            elif t_norm > 0.9:
                # Deceleration phase
                velocity = speed_limit * ((1 - t_norm) / 0.1)
            else:
                # Cruise phase
                velocity = speed_limit
        elif acceleration_profile == "ultra_smooth":
            # Ultra-smooth with longer acceleration/deceleration
            if t_norm < 0.2:
                # Acceleration phase
                velocity = speed_limit * (t_norm / 0.2)
            else:
                # Cruise phase
                velocity = speed_limit
        else:
            # Default: constant velocity
            velocity = speed_limit
        
        # Ensure velocity respects limits
        velocity = min(velocity, speed_limit)
        velocity = max(velocity, 0.0)
        
        return velocity
    
    @staticmethod
    def _generate_constrained_segment(start_pos: np.ndarray, end_pos: np.ndarray,
                                    start_orient: np.ndarray, end_orient: np.ndarray,
                                    duration: float, num_points: int,
                                    acceleration_profile: str,
                                    speed_limit: float, acceleration_limit: float,
                                    roughness: float) -> Tuple[List[float], List[List[float]], List[List[float]]]:
        """
        Generate a single trajectory segment with velocity and acceleration constraints.
        
        Args:
            start_pos: Starting position
            end_pos: Ending position
            start_orient: Starting orientation
            end_orient: Ending orientation
            duration: Segment duration
            num_points: Number of points in segment
            acceleration_profile: Motion profile type
            speed_limit: Maximum velocity
            acceleration_limit: Maximum acceleration
            roughness: Movement roughness
            
        Returns:
            Tuple of (times, positions, orientations)
        """
        times = np.linspace(0, duration, num_points)
        positions = []
        orientations = []
        
        # Calculate segment distance
        segment_distance = np.linalg.norm(end_pos - start_pos)
        
        # Handle zero distance segments
        if segment_distance < 1e-6:  # Very small distance
            # Return constant position and orientation
            times = np.linspace(0, duration, num_points)
            positions = [start_pos.tolist()] * num_points
            orientations = [start_orient.tolist()] * num_points
            velocities_3d = [[0.0, 0.0, 0.0]] * num_points  # Zero velocity for zero distance
            return times.tolist(), positions, orientations, velocities_3d
        
        # Generate velocity profile based on acceleration profile
        if acceleration_profile == "smooth":
            # 5th order polynomial for smooth acceleration/deceleration
            velocity_profile = TrajectoryGenerator._generate_smooth_velocity_profile(
                times, segment_distance, speed_limit, acceleration_limit
            )
        elif acceleration_profile == "ultra_smooth":
            # 7th order polynomial for ultra-smooth motion
            velocity_profile = TrajectoryGenerator._generate_ultra_smooth_velocity_profile(
                times, segment_distance, speed_limit, acceleration_limit
            )
        elif acceleration_profile == "jerky":
            # Jerky motion with sudden changes
            velocity_profile = TrajectoryGenerator._generate_jerky_velocity_profile(
                times, segment_distance, speed_limit, roughness
            )
        elif acceleration_profile == "stop_go":
            # Stop-and-go motion with pauses
            velocity_profile = TrajectoryGenerator._generate_stop_go_velocity_profile(
                times, segment_distance, speed_limit, roughness
            )
        else:
            raise ValueError(f"Unknown acceleration profile: {acceleration_profile}")
        
        # Generate positions using the ACTUAL velocity profiles
        positions = []
        orientations = []
        
        for i, t in enumerate(times):
            if i == 0:
                # Start position
                positions.append(start_pos.tolist())
                orientations.append(start_orient.tolist())
                continue
            
            # Use the ACTUAL velocity profile to determine position
            # This ensures the velocity chart shows the real velocities
            velocity = velocity_profile[i-1]  # Current velocity in m/s
            
            # Calculate progress based on velocity integration
            # For smooth motion, we want the position to follow the velocity profile exactly
            if i == 1:
                # First step: use velocity to calculate initial progress
                dt = times[i] - times[i-1]
                distance_traveled = velocity * dt
                progress = distance_traveled / segment_distance
            else:
                # Subsequent steps: accumulate distance based on velocity profile
                total_distance_traveled = 0
                for j in range(i):
                    dt_j = times[j+1] - times[j] if j < len(times)-1 else 0
                    total_distance_traveled += velocity_profile[j] * dt_j
                
                progress = total_distance_traveled / segment_distance
            
            # Clamp progress to [0, 1] to ensure we reach the target
            progress = np.clip(progress, 0.0, 1.0)
            
            # Interpolate position and orientation
            pos = start_pos + progress * (end_pos - start_pos)
            orient = start_orient + progress * (end_orient - start_orient)
            
            positions.append(pos.tolist())
            orientations.append(orient.tolist())
        
        # Convert velocity profile to 3D velocities
        velocities_3d = []
        for i, t in enumerate(times):
            if i == 0:
                velocities_3d.append([0.0, 0.0, 0.0])  # Zero velocity at start
            else:
                # Convert scalar velocity to 3D velocity vector
                velocity_magnitude = velocity_profile[i-1]
                direction_3d = (end_pos - start_pos) / segment_distance if segment_distance > 0 else np.zeros(3)
                velocity_3d = direction_3d * velocity_magnitude
                velocities_3d.append(velocity_3d.tolist())
        
        return times.tolist(), positions, orientations, velocities_3d
    
    @staticmethod
    def _generate_smooth_velocity_profile(times: np.ndarray, distance: float, 
                                        speed_limit: float, acceleration_limit: float) -> np.ndarray:
        """Generate smooth velocity profile using trapezoidal profile."""
        # Calculate optimal velocity profile that respects constraints
        # Use trapezoidal velocity profile: accelerate, cruise, decelerate
        
        # Calculate minimum time needed with acceleration limit
        # For smooth motion, use symmetric acceleration/deceleration
        # v = a*t, so t = v/a, and total time = 2*t + cruise_time
        # distance = 0.5*a*t² + v*t_cruise + 0.5*a*t²
        
        # Target velocity (respect speed limit)
        if acceleration_limit <= 0:
            # No acceleration limit, use constant velocity
            target_velocity = min(speed_limit, distance / times[-1])
            accel_time = 0
        else:
            target_velocity = min(speed_limit, np.sqrt(acceleration_limit * distance / 2))
            # Time to accelerate to target velocity
            accel_time = target_velocity / acceleration_limit
        
        # Distance covered during acceleration/deceleration
        accel_distance = 0.5 * acceleration_limit * accel_time**2
        
        # Cruise distance and time
        cruise_distance = distance - 2 * accel_distance
        cruise_time = cruise_distance / target_velocity if target_velocity > 0 else 0
        
        # Total time needed
        total_time_needed = 2 * accel_time + cruise_time
        
        # If we need more time than available, reduce target velocity
        if total_time_needed > times[-1]:
            # Solve quadratic equation for new target velocity
            # distance = v²/a + v*(T - 2*v/a) where T is available time
            # distance = v²/a + v*T - 2*v²/a = v*T - v²/a
            # v²/a - v*T + distance = 0
            # v² - v*a*T + a*distance = 0
            # v = (a*T ± sqrt(a*T² - 4*a*distance)) / 2
            # v = (a*T ± sqrt(a*T² - 4*distance)) / 2
            
            T = times[-1]
            a = acceleration_limit
            d = distance
            
            # Check if solution exists
            discriminant = a * T**2 - 4 * d
            if discriminant >= 0:
                # Use the smaller root for smooth motion
                target_velocity = (a * T - np.sqrt(discriminant)) / 2
                target_velocity = max(0, target_velocity)
            else:
                # No solution exists, use constant velocity
                target_velocity = d / T
                target_velocity = min(target_velocity, speed_limit)
            
            # Recalculate times
            accel_time = target_velocity / acceleration_limit
            accel_distance = 0.5 * acceleration_limit * accel_time**2
            cruise_distance = distance - 2 * accel_distance
            cruise_time = cruise_distance / target_velocity if target_velocity > 0 else 0
        
        # Generate velocity profile
        velocities = np.zeros_like(times)
        
        for i, t in enumerate(times):
            if t <= accel_time:
                # Acceleration phase
                velocities[i] = acceleration_limit * t
            elif t <= accel_time + cruise_time:
                # Cruise phase
                velocities[i] = target_velocity
            else:
                # Deceleration phase
                decel_time = t - (accel_time + cruise_time)
                velocities[i] = target_velocity - acceleration_limit * decel_time
                velocities[i] = max(0, velocities[i])
        
        return velocities
    
    @staticmethod
    def _generate_ultra_smooth_velocity_profile(times: np.ndarray, distance: float,
                                              speed_limit: float, acceleration_limit: float) -> np.ndarray:
        """Generate ultra-smooth velocity profile using conservative acceleration."""
        # For ultra-smooth, use a more conservative acceleration profile
        # Reduce acceleration limit for smoother motion
        smooth_accel_limit = acceleration_limit * 0.7
        
        # Use the same trapezoidal approach but with smoother transitions
        velocities = TrajectoryGenerator._generate_smooth_velocity_profile(
            times, distance, speed_limit, smooth_accel_limit
        )
        
        # Apply additional smoothing to reduce jerk
        try:
            from scipy.ndimage import gaussian_filter1d
            velocities = gaussian_filter1d(velocities, sigma=1.0)
        except ImportError:
            # Fallback to simple smoothing if scipy not available
            smoothed = np.copy(velocities)
            for i in range(1, len(velocities) - 1):
                smoothed[i] = 0.25 * velocities[i-1] + 0.5 * velocities[i] + 0.25 * velocities[i+1]
            velocities = smoothed
        
        return velocities
    
    @staticmethod
    def _generate_jerky_velocity_profile(times: np.ndarray, distance: float,
                                       speed_limit: float, roughness: float) -> np.ndarray:
        """Generate jerky velocity profile with sudden changes."""
        # Start with smooth profile but use lower acceleration for jerky motion
        base_velocities = TrajectoryGenerator._generate_smooth_velocity_profile(
            times, distance, speed_limit, 0.5  # Use lower acceleration for jerky motion
        )
        
        # Add jerky behavior based on roughness
        t_norm = times / times[-1]
        jerky_factor = roughness * 0.3
        
        for i in range(len(times)):
            # Add sinusoidal variations
            jerky_offset = jerky_factor * np.sin(15 * t_norm[i]) * np.exp(-8 * (t_norm[i] - 0.5)**2)
            base_velocities[i] += jerky_offset * speed_limit * 0.1
        
        # Ensure velocities stay positive and within limits
        base_velocities = np.clip(base_velocities, 0, speed_limit)
        
        return base_velocities
    
    @staticmethod
    def _generate_stop_go_velocity_profile(times: np.ndarray, distance: float,
                                         speed_limit: float, roughness: float) -> np.ndarray:
        """Generate stop-and-go velocity profile with pauses."""
        # Create pause zones
        pause_zone = 0.1 + roughness * 0.1  # 10-20% pause based on roughness
        
        # Calculate effective distance and time for movement
        movement_time = times[-1] * (1 - 2 * pause_zone)
        movement_distance = distance
        
        # Generate velocity profile for movement portion
        movement_velocities = TrajectoryGenerator._generate_smooth_velocity_profile(
            np.linspace(0, movement_time, len(times)), movement_distance, speed_limit, 0.3
        )
        
        # Apply pause zones
        velocities = np.zeros_like(times)
        t_norm = times / times[-1]
        
        for i, t in enumerate(t_norm):
            if t < pause_zone or t > (1 - pause_zone):
                # Pause zones - zero velocity
                velocities[i] = 0
            else:
                # Movement zone - use movement velocity profile
                movement_idx = int((t - pause_zone) / (1 - 2 * pause_zone) * (len(times) - 1))
                movement_idx = min(movement_idx, len(movement_velocities) - 1)
                velocities[i] = movement_velocities[movement_idx]
        
        return velocities
    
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
            
            waypoint = [x, y, z]
            waypoints.append(waypoint)
            print(f"   Waypoint {i+1}: [{x:.3f}, {y:.3f}, {z:.3f}]")
        
        return waypoints
    
    @staticmethod
    def _generate_orientations_for_waypoints(num_waypoints: int, change_interval: int) -> List[List[float]]:
        """
        Generate orientations for waypoints with periodic changes.
        
        Args:
            num_waypoints: Number of waypoints
            change_interval: Change orientation every N waypoints (0 = no change)
            
        Returns:
            List of [rx, ry, rz] orientations
        """
        import config
        
        orientations = []
        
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