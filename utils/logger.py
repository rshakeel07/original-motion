"""
Logging utility for recording trajectory execution data.
Saves position, velocity, and command data for analysis.
"""

import csv
import time
import os
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import config
from utils.orientation import process_kuka_orientation, create_orientation_arrow


class DataLogger:
    """
    Logger for recording trajectory execution data.
    Saves data to CSV files for post-analysis.
    """
    
    def __init__(self, log_dir: str = None):
        self.log_dir = log_dir or config.LOG_DIR
        self.log_file = None
        self.csv_writer = None
        self.is_logging = False
        
        # Ensure log directory exists
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)
    
    def start_logging(self, trajectory_name: str = "trajectory"):
        """Start logging to a new file."""
        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"{trajectory_name}_{timestamp}.csv"
        filepath = os.path.join(self.log_dir, filename)
        
        self.log_file = open(filepath, 'w', newline='')
        self.csv_writer = csv.writer(self.log_file)
        
        # Write header
        header = [
            'timestamp', 'time',
            'desired_x', 'desired_y', 'desired_z',
            'actual_x', 'actual_y', 'actual_z',
            'error_x', 'error_y', 'error_z',
            'command_vx', 'command_vy', 'command_vz',
            'command_wx', 'command_wy', 'command_wz'
        ]
        self.csv_writer.writerow(header)
        
        self.is_logging = True
        self.start_time = time.time()
        print(f"📝 Started logging to {filepath}")
    
    def log_data(self, desired_state: Dict[str, Any], 
                 actual_feedback: Dict[str, Any], 
                 command: np.ndarray):
        """Log one data point."""
        if not self.is_logging or not self.csv_writer:
            return
        
        current_time = time.time()
        elapsed_time = current_time - self.start_time
        
        # Extract data
        desired_pos = desired_state['position']
        actual_pos = actual_feedback['position']
        error = desired_pos - actual_pos
        
        # Write row
        row = [
            current_time, elapsed_time,
            desired_pos[0], desired_pos[1], desired_pos[2],
            actual_pos[0], actual_pos[1], actual_pos[2],
            error[0], error[1], error[2],
            command[0], command[1], command[2],
            command[3], command[4], command[5]
        ]
        self.csv_writer.writerow(row)
    
    def stop_logging(self):
        """Stop logging and close file."""
        if self.log_file:
            self.log_file.close()
            self.log_file = None
            self.csv_writer = None
            self.is_logging = False
            print("📝 Stopped logging")
    
    def get_log_summary(self) -> Dict[str, Any]:
        """Get summary statistics from the log file."""
        if not self.log_file:
            return {}
        
        # This would read the CSV and compute statistics
        # Implementation depends on specific analysis needs
        return {"status": "Logging active"}


class RealTimePlotter:
    """
    Real-time plotting utility for trajectory visualization.
    Requires matplotlib for visualization.
    """
    
    def __init__(self):
        self.fig = None
        self.ax = None
        self.trajectory_line = None
        self.actual_line = None
        self.desired_line = None
        
    def setup_plot(self):
        """Initialize the plot with fixed workspace boundaries."""
        try:
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D
            import config
            
            self.fig = plt.figure(figsize=(12, 10))
            self.ax = self.fig.add_subplot(111, projection='3d')
            
            # Set fixed axis limits based on workspace boundaries
            self.ax.set_xlim(config.POSITION_LIMITS['x_min'], config.POSITION_LIMITS['x_max'])
            self.ax.set_ylim(config.POSITION_LIMITS['y_min'], config.POSITION_LIMITS['y_max'])
            self.ax.set_zlim(config.POSITION_LIMITS['z_min'], config.POSITION_LIMITS['z_max'])
            
            self.ax.set_xlabel('X (m)')
            self.ax.set_ylabel('Y (m)')
            self.ax.set_zlabel('Z (m)')
            self.ax.set_title('KUKA Trajectory Execution - Fixed Workspace View')
            
            # Add workspace boundary visualization
            self._plot_workspace_boundaries()
            
            plt.ion()  # Enable interactive mode
            plt.show()
            
        except ImportError:
            print("⚠️  matplotlib not available for real-time plotting")
    
    def _plot_workspace_boundaries(self):
        """Plot workspace boundaries as a wireframe cube."""
        try:
            import matplotlib.pyplot as plt
            import config
            
            # Get workspace boundaries
            x_min, x_max = config.POSITION_LIMITS['x_min'], config.POSITION_LIMITS['x_max']
            y_min, y_max = config.POSITION_LIMITS['y_min'], config.POSITION_LIMITS['y_max']
            z_min, z_max = config.POSITION_LIMITS['z_min'], config.POSITION_LIMITS['z_max']
            
            # Create wireframe cube for workspace boundaries
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection
            import numpy as np
            
            # Define the 8 vertices of the workspace cube
            vertices = np.array([
                [x_min, y_min, z_min], [x_max, y_min, z_min],
                [x_max, y_max, z_min], [x_min, y_max, z_min],
                [x_min, y_min, z_max], [x_max, y_min, z_max],
                [x_max, y_max, z_max], [x_min, y_max, z_max]
            ])
            
            # Define the 6 faces of the cube
            faces = [
                [vertices[0], vertices[1], vertices[2], vertices[3]],  # Bottom
                [vertices[4], vertices[5], vertices[6], vertices[7]],  # Top
                [vertices[0], vertices[1], vertices[5], vertices[4]],  # Front
                [vertices[2], vertices[3], vertices[7], vertices[6]],  # Back
                [vertices[0], vertices[3], vertices[7], vertices[4]],  # Left
                [vertices[1], vertices[2], vertices[6], vertices[5]]   # Right
            ]
            
            # Create wireframe collection
            poly3d = Poly3DCollection(faces, alpha=0.1, facecolor='gray', edgecolor='red', linewidth=1)
            self.ax.add_collection3d(poly3d)
            
        except Exception as e:
            print(f"⚠️  Could not plot workspace boundaries: {e}")
    
    def update_plot(self, desired_pos: np.ndarray, actual_pos: np.ndarray, 
                   desired_vel: np.ndarray = None, actual_vel: np.ndarray = None,
                   trajectory_points: List[np.ndarray] = None,
                   desired_orientation: np.ndarray = None, actual_orientation: np.ndarray = None):
        """Update the plot with new data while maintaining fixed view."""
        try:
            import matplotlib.pyplot as plt
            import config
            import numpy as np
            
            if self.ax is None:
                return
            
            # Clear previous data but maintain workspace boundaries
            self.ax.clear()
            
            # Reset fixed axis limits
            self.ax.set_xlim(config.POSITION_LIMITS['x_min'], config.POSITION_LIMITS['x_max'])
            self.ax.set_ylim(config.POSITION_LIMITS['y_min'], config.POSITION_LIMITS['y_max'])
            self.ax.set_zlim(config.POSITION_LIMITS['z_min'], config.POSITION_LIMITS['z_max'])
            
            self.ax.set_xlabel('X (m)')
            self.ax.set_ylabel('Y (m)')
            self.ax.set_zlabel('Z (m)')
            
            # Calculate safety information
            def calculate_safety_info(pos):
                """Calculate distance to nearest boundary and safety status."""
                x, y, z = pos[0], pos[1], pos[2]
                
                # Distance to each boundary
                dist_to_x_min = x - config.POSITION_LIMITS['x_min']
                dist_to_x_max = config.POSITION_LIMITS['x_max'] - x
                dist_to_y_min = y - config.POSITION_LIMITS['y_min']
                dist_to_y_max = config.POSITION_LIMITS['y_max'] - y
                dist_to_z_min = z - config.POSITION_LIMITS['z_min']
                dist_to_z_max = config.POSITION_LIMITS['z_max'] - z
                
                # Find minimum distance to any boundary
                min_distances = [dist_to_x_min, dist_to_x_max, dist_to_y_min, 
                               dist_to_y_max, dist_to_z_min, dist_to_z_max]
                min_distance = min(min_distances)
                
                # Check if within safety padding
                padded_bounds = {
                    'x_min': config.POSITION_LIMITS['x_min'] + config.SAFETY_PADDING,
                    'x_max': config.POSITION_LIMITS['x_max'] - config.SAFETY_PADDING,
                    'y_min': config.POSITION_LIMITS['y_min'] + config.SAFETY_PADDING,
                    'y_max': config.POSITION_LIMITS['y_max'] - config.SAFETY_PADDING,
                    'z_min': config.POSITION_LIMITS['z_min'] + config.SAFETY_PADDING,
                    'z_max': config.POSITION_LIMITS['z_max'] - config.SAFETY_PADDING
                }
                
                within_padding = (
                    padded_bounds['x_min'] <= x <= padded_bounds['x_max'] and
                    padded_bounds['y_min'] <= y <= padded_bounds['y_max'] and
                    padded_bounds['z_min'] <= z <= padded_bounds['z_max']
                )
                
                return min_distance, within_padding
            
            # Calculate safety info for both positions
            desired_min_dist, desired_safe = calculate_safety_info(desired_pos)
            actual_min_dist, actual_safe = calculate_safety_info(actual_pos)
            
            # Create enhanced title with safety information
            title = 'KUKA Trajectory Execution - Fixed Workspace View'
            
            # Add velocity information
            if desired_vel is not None and actual_vel is not None:
                desired_speed = np.linalg.norm(desired_vel[:3])
                actual_speed = np.linalg.norm(actual_vel[:3])
                title += f'\nDesired Speed: {desired_speed:.3f} m/s | Actual Speed: {actual_speed:.3f} m/s'
            
            # Add safety information
            title += f'\nSafety: Desired dist={desired_min_dist:.3f}m ({("✅" if desired_safe else "⚠️")}) | '
            title += f'Actual dist={actual_min_dist:.3f}m ({("✅" if actual_safe else "⚠️")})'
            
            self.ax.set_title(title)
            
            # Re-plot workspace boundaries
            self._plot_workspace_boundaries()
            
            # Plot planned trajectory if provided
            if trajectory_points:
                trajectory_array = np.array(trajectory_points)
                self.ax.plot(trajectory_array[:, 0], trajectory_array[:, 1], 
                           trajectory_array[:, 2], 'b-', alpha=0.7, linewidth=2, label='Planned Path')
            
            # Plot current desired and actual positions with safety color coding
            desired_color = 'green' if desired_safe else 'orange'
            actual_color = 'red' if actual_safe else 'darkred'
            
            self.ax.scatter(desired_pos[0], desired_pos[1], desired_pos[2], 
                          c=desired_color, s=150, marker='o', label='Desired Position')
            self.ax.scatter(actual_pos[0], actual_pos[1], actual_pos[2], 
                          c=actual_color, s=150, marker='s', label='Actual Position')
            
            # Draw orientation arrows if orientation data is provided
            arrow_length = 0.05  # 5cm arrow length
            
            # Default neutral orientation if not provided
            neutral_orientation = np.array([np.pi, 0.0, -np.pi])  # rx=π, ry=0, rz=-π (pointing down)
            
            # Draw desired orientation arrow
            if desired_orientation is not None:
                desired_processed = process_kuka_orientation(desired_orientation)
            else:
                desired_processed = neutral_orientation
                
            desired_start, desired_end = create_orientation_arrow(desired_pos, desired_processed, arrow_length)
            self.ax.quiver(desired_start[0], desired_start[1], desired_start[2],
                          desired_end[0] - desired_start[0], 
                          desired_end[1] - desired_start[1], 
                          desired_end[2] - desired_start[2],
                          color=desired_color, arrow_length_ratio=0.3, linewidth=2, label='Desired Orientation')
            
            # Draw actual orientation arrow
            if actual_orientation is not None:
                actual_processed = process_kuka_orientation(actual_orientation)
            else:
                actual_processed = neutral_orientation
                
            actual_start, actual_end = create_orientation_arrow(actual_pos, actual_processed, arrow_length)
            self.ax.quiver(actual_start[0], actual_start[1], actual_start[2],
                          actual_end[0] - actual_start[0], 
                          actual_end[1] - actual_start[1], 
                          actual_end[2] - actual_start[2],
                          color=actual_color, arrow_length_ratio=0.3, linewidth=2, label='Actual Orientation')
            
            # Add legend
            self.ax.legend(loc='upper right')
            
            # Set equal aspect ratio for better visualization
            self.ax.set_box_aspect([1, 1, 1])
            
            plt.draw()
            plt.pause(0.01)
            
        except Exception as e:
            print(f"⚠️  Plot update failed: {e}")
    
    def close_plot(self):
        """Close the plot."""
        try:
            import matplotlib.pyplot as plt
            plt.close(self.fig)
        except:
            pass 