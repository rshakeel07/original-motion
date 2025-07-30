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
                   trajectory_points: List[np.ndarray] = None):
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
            
            # Create title with velocity information
            title = 'KUKA Trajectory Execution - Fixed Workspace View'
            if desired_vel is not None and actual_vel is not None:
                desired_speed = np.linalg.norm(desired_vel[:3])  # Only xyz components
                actual_speed = np.linalg.norm(actual_vel[:3])
                title += f'\nDesired Speed: {desired_speed:.3f} m/s | Actual Speed: {actual_speed:.3f} m/s'
            
            self.ax.set_title(title)
            
            # Re-plot workspace boundaries
            self._plot_workspace_boundaries()
            
            # Plot planned trajectory if provided
            if trajectory_points:
                trajectory_array = np.array(trajectory_points)
                self.ax.plot(trajectory_array[:, 0], trajectory_array[:, 1], 
                           trajectory_array[:, 2], 'b-', alpha=0.7, linewidth=2, label='Planned Path')
            
            # Plot current desired and actual positions
            self.ax.scatter(desired_pos[0], desired_pos[1], desired_pos[2], 
                          c='green', s=150, marker='o', label='Desired Position')
            self.ax.scatter(actual_pos[0], actual_pos[1], actual_pos[2], 
                          c='red', s=150, marker='s', label='Actual Position')
            
            # Note: Velocity values are shown in the title, no arrows needed
            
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