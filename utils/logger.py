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
        """Initialize the plot."""
        try:
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D
            
            self.fig = plt.figure(figsize=(10, 8))
            self.ax = self.fig.add_subplot(111, projection='3d')
            
            self.ax.set_xlabel('X (m)')
            self.ax.set_ylabel('Y (m)')
            self.ax.set_zlabel('Z (m)')
            self.ax.set_title('Trajectory Execution')
            
            plt.ion()  # Enable interactive mode
            plt.show()
            
        except ImportError:
            print("⚠️  matplotlib not available for real-time plotting")
    
    def update_plot(self, desired_pos: np.ndarray, actual_pos: np.ndarray, 
                   trajectory_points: List[np.ndarray] = None):
        """Update the plot with new data."""
        try:
            import matplotlib.pyplot as plt
            
            if self.ax is None:
                return
            
            # Clear previous data
            self.ax.clear()
            self.ax.set_xlabel('X (m)')
            self.ax.set_ylabel('Y (m)')
            self.ax.set_zlabel('Z (m)')
            self.ax.set_title('Trajectory Execution')
            
            # Plot trajectory if provided
            if trajectory_points:
                trajectory_array = np.array(trajectory_points)
                self.ax.plot(trajectory_array[:, 0], trajectory_array[:, 1], 
                           trajectory_array[:, 2], 'b-', alpha=0.5, label='Planned')
            
            # Plot current desired and actual positions
            self.ax.scatter(desired_pos[0], desired_pos[1], desired_pos[2], 
                          c='green', s=100, label='Desired')
            self.ax.scatter(actual_pos[0], actual_pos[1], actual_pos[2], 
                          c='red', s=100, label='Actual')
            
            self.ax.legend()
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