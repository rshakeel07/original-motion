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
            'command_wx', 'command_wy', 'command_wz',
            'desired_rx', 'desired_ry', 'desired_rz',
            'actual_rx', 'actual_ry', 'actual_rz',
            'orientation_error_rx', 'orientation_error_ry', 'orientation_error_rz'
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
        actual_pos = actual_feedback['position'][:3]  # Only xyz position
        error = desired_pos - actual_pos
        
        # Extract orientation data
        desired_orientation = desired_state.get('orientation', [0, 0, 0])
        actual_orientation = actual_feedback['position'][3:6] if len(actual_feedback['position']) >= 6 else [0, 0, 0]
        orientation_error = np.array(desired_orientation) - np.array(actual_orientation)
        
        # Write row
        row = [
            current_time, elapsed_time,
            desired_pos[0], desired_pos[1], desired_pos[2],
            actual_pos[0], actual_pos[1], actual_pos[2],
            error[0], error[1], error[2],
            command[0], command[1], command[2],
            command[3], command[4], command[5],
            desired_orientation[0], desired_orientation[1], desired_orientation[2],
            actual_orientation[0], actual_orientation[1], actual_orientation[2],
            orientation_error[0], orientation_error[1], orientation_error[2]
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
    
    def __init__(self, show_velocity=False, show_orientation=False, show_position_only=False, show_commands=False):
        self.fig = None
        self.ax = None
        self.vel_ax = None  # Velocity subplot
        self.orient_ax = None  # Orientation subplot
        self.cmd_ax = None  # Command subplot
        self.trajectory_line = None
        self.actual_line = None
        self.desired_line = None
        self.velocity_lines = {'xyz': [], 'orientation': []}  # Store velocity history
        self.orientation_lines = {'rx': [], 'ry': [], 'rz': []}  # Store orientation history
        self.command_lines = {'vx': [], 'vy': [], 'vz': [], 'wx': [], 'wy': [], 'wz': []}  # Store command history
        self.show_velocity = show_velocity
        self.show_orientation = show_orientation
        self.show_position_only = show_position_only
        self.show_commands = show_commands
        self.buttons = {}  # Store button widgets
        self.layout_changed = False  # Flag to indicate layout needs updating
        
        # Parameter visibility settings
        self.show_vx = True
        self.show_vy = True
        self.show_vz = True
        self.show_wx = True
        self.show_wy = True
        self.show_wz = True
        self.show_rx = True
        self.show_ry = True
        self.show_rz = True
        
    def setup_plot(self):
        """Initialize the plot with fixed workspace boundaries."""
        try:
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D
            import config
            
            # Determine layout based on which charts are enabled
            charts_enabled = sum([self.show_velocity, self.show_orientation, self.show_commands])
            
            if charts_enabled == 3:
                # All three charts
                self.fig = plt.figure(figsize=(16, 20))
                gs = self.fig.add_gridspec(4, 1, height_ratios=[2, 1, 1, 1])
                self.ax = self.fig.add_subplot(gs[0], projection='3d')
                self.vel_ax = self.fig.add_subplot(gs[1]) if self.show_velocity else None
                self.orient_ax = self.fig.add_subplot(gs[2]) if self.show_orientation else None
                self.cmd_ax = self.fig.add_subplot(gs[3]) if self.show_commands else None
            elif charts_enabled == 2:
                # Two charts
                self.fig = plt.figure(figsize=(16, 16))
                gs = self.fig.add_gridspec(3, 1, height_ratios=[2, 1, 1])
                self.ax = self.fig.add_subplot(gs[0], projection='3d')
                
                # Determine which two charts to show
                chart_idx = 1
                if self.show_velocity:
                    self.vel_ax = self.fig.add_subplot(gs[chart_idx])
                    chart_idx += 1
                else:
                    self.vel_ax = None
                    
                if self.show_orientation:
                    self.orient_ax = self.fig.add_subplot(gs[chart_idx])
                    chart_idx += 1
                else:
                    self.orient_ax = None
                    
                if self.show_commands:
                    self.cmd_ax = self.fig.add_subplot(gs[chart_idx])
                    chart_idx += 1
                else:
                    self.cmd_ax = None
            elif charts_enabled == 1:
                # One chart
                self.fig = plt.figure(figsize=(16, 12))
                gs = self.fig.add_gridspec(2, 1, height_ratios=[2, 1])
                self.ax = self.fig.add_subplot(gs[0], projection='3d')
                
                if self.show_velocity:
                    self.vel_ax = self.fig.add_subplot(gs[1])
                    self.orient_ax = None
                    self.cmd_ax = None
                elif self.show_orientation:
                    self.vel_ax = None
                    self.orient_ax = self.fig.add_subplot(gs[1])
                    self.cmd_ax = None
                elif self.show_commands:
                    self.vel_ax = None
                    self.orient_ax = None
                    self.cmd_ax = self.fig.add_subplot(gs[1])
            else:
                # No charts, just position
                self.fig = plt.figure(figsize=(12, 10))
                self.ax = self.fig.add_subplot(111, projection='3d')
                self.vel_ax = None
                self.orient_ax = None
                self.cmd_ax = None
            
            # Set fixed axis limits based on workspace boundaries
            self.ax.set_xlim(config.POSITION_LIMITS['x_min'], config.POSITION_LIMITS['x_max'])
            self.ax.set_ylim(config.POSITION_LIMITS['y_min'], config.POSITION_LIMITS['y_max'])
            self.ax.set_zlim(config.POSITION_LIMITS['z_min'], config.POSITION_LIMITS['z_max'])
            
            # Optimize view for focused workspace (better zoom and angle)
            self.ax.view_init(elev=20, azim=45)  # Better viewing angle for focused workspace
            
            self.ax.set_xlabel('X (m)')
            self.ax.set_ylabel('Y (m)')
            self.ax.set_zlabel('Z (m)')
            self.ax.set_title('KUKA Trajectory Execution - Focused Workspace View')
            
            # Setup velocity subplot only if enabled
            if self.show_velocity and self.vel_ax is not None:
                self.vel_ax.set_xlabel('Time (s)')
                self.vel_ax.set_ylabel('Velocity (m/s or rad/s)')
                self.vel_ax.set_title('Velocity Tracking')
                self.vel_ax.grid(True, alpha=0.3)
            
            # Setup orientation subplot only if enabled
            if self.show_orientation and self.orient_ax is not None:
                self.orient_ax.set_xlabel('Time (s)')
                self.orient_ax.set_ylabel('Orientation (rad)')
                self.orient_ax.set_title('Orientation Tracking')
                self.orient_ax.grid(True, alpha=0.3)
            
            # Setup commands subplot only if enabled
            if self.show_commands and self.cmd_ax is not None:
                self.cmd_ax.set_xlabel('Time (s)')
                self.cmd_ax.set_ylabel('Command Velocity (m/s or rad/s)')
                self.cmd_ax.set_title('Commands Sent to KUKA')
                self.cmd_ax.grid(True, alpha=0.3)
            
            # Add workspace boundary visualization
            self._plot_workspace_boundaries()
            
            # Add interactive buttons
            self._add_control_buttons()
            
            plt.ion()  # Enable interactive mode
            plt.show()
            
        except ImportError:
            print("⚠️  matplotlib not available for real-time plotting")
    
    def _add_control_buttons(self):
        """Add interactive control buttons to the plot."""
        try:
            import matplotlib.pyplot as plt
            from matplotlib.widgets import Button
            
            # Create button axes - positioned at the very top, outside the plot area
            button_height = 0.03
            button_width = 0.12
            button_spacing = 0.01
            
            # Position buttons at the very top of the figure, above all plots
            button_y = 0.97
            
            # Velocity toggle button
            vel_button_ax = plt.axes([0.02, button_y, button_width, button_height])
            self.buttons['velocity'] = Button(vel_button_ax, 'Velocity', color='lightblue')
            self.buttons['velocity'].on_clicked(self._toggle_velocity)
            
            # Orientation toggle button
            orient_button_ax = plt.axes([0.02 + button_width + button_spacing, button_y, button_width, button_height])
            self.buttons['orientation'] = Button(orient_button_ax, 'Orientation', color='lightgreen')
            self.buttons['orientation'].on_clicked(self._toggle_orientation)
            
            # Position-only toggle button
            pos_button_ax = plt.axes([0.02 + 2*(button_width + button_spacing), button_y, button_width, button_height])
            self.buttons['position_only'] = Button(pos_button_ax, 'Position Only', color='lightcoral')
            self.buttons['position_only'].on_clicked(self._toggle_position_only)
            
            # Commands toggle button
            cmd_button_ax = plt.axes([0.02 + 3*(button_width + button_spacing), button_y, button_width, button_height])
            self.buttons['commands'] = Button(cmd_button_ax, 'Commands', color='lightyellow')
            self.buttons['commands'].on_clicked(self._toggle_commands)
            
            # Update button colors based on current state
            self._update_button_colors()
            
        except Exception as e:
            print(f"⚠️  Could not add control buttons: {e}")
    
    def _toggle_velocity(self, event):
        """Toggle velocity chart visibility."""
        self.show_velocity = not self.show_velocity
        self.layout_changed = True
        self._update_button_colors()
        print(f"📊 Velocity chart: {'ON' if self.show_velocity else 'OFF'}")
    
    def _toggle_orientation(self, event):
        """Toggle orientation chart visibility."""
        self.show_orientation = not self.show_orientation
        self.layout_changed = True
        self._update_button_colors()
        print(f"📐 Orientation chart: {'ON' if self.show_orientation else 'OFF'}")
    
    def _toggle_position_only(self, event):
        """Toggle position-only mode."""
        self.show_position_only = not self.show_position_only
        self.layout_changed = True
        self._update_button_colors()
        print(f"🎯 Position-only mode: {'ON' if self.show_position_only else 'OFF'}")
    
    def _toggle_commands(self, event):
        """Toggle commands chart visibility."""
        self.show_commands = not self.show_commands
        self.layout_changed = True
        self._update_button_colors()
        print(f"📤 Commands chart: {'ON' if self.show_commands else 'OFF'}")
    
    def _update_button_colors(self):
        """Update button colors to reflect current state."""
        try:
            # Velocity button
            if self.show_velocity:
                self.buttons['velocity'].color = 'lightblue'
                self.buttons['velocity'].label.set_text('Velocity ✓')
            else:
                self.buttons['velocity'].color = 'lightgray'
                self.buttons['velocity'].label.set_text('Velocity')
            
            # Orientation button
            if self.show_orientation:
                self.buttons['orientation'].color = 'lightgreen'
                self.buttons['orientation'].label.set_text('Orientation ✓')
            else:
                self.buttons['orientation'].color = 'lightgray'
                self.buttons['orientation'].label.set_text('Orientation')
            
            # Position-only button
            if self.show_position_only:
                self.buttons['position_only'].color = 'lightcoral'
                self.buttons['position_only'].label.set_text('Position Only ✓')
            else:
                self.buttons['position_only'].color = 'lightgray'
                self.buttons['position_only'].label.set_text('Position Only')
            
            # Commands button
            if self.show_commands:
                self.buttons['commands'].color = 'lightyellow'
                self.buttons['commands'].label.set_text('Commands ✓')
            else:
                self.buttons['commands'].color = 'lightgray'
                self.buttons['commands'].label.set_text('Commands')
            
            # Redraw buttons
            for button in self.buttons.values():
                button.ax.figure.canvas.draw_idle()
                
        except Exception as e:
            print(f"⚠️  Could not update button colors: {e}")
    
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
    
    def _update_velocity_plot(self, desired_vel: np.ndarray, actual_vel: np.ndarray):
        """Update the velocity subplot with new velocity data."""
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            import time
            
            if self.vel_ax is None:
                return
            
            # Get current time for x-axis
            current_time = time.time()
            
            # Extract velocity components
            # Position velocities (xyz)
            desired_vel_xyz = desired_vel[:3] if len(desired_vel) >= 3 else np.zeros(3)
            actual_vel_xyz = actual_vel[:3] if len(actual_vel) >= 3 else np.zeros(3)
            
            # Orientation velocities (rx, ry, rz)
            desired_vel_orientation = desired_vel[3:6] if len(desired_vel) >= 6 else np.zeros(3)
            actual_vel_orientation = actual_vel[3:6] if len(actual_vel) >= 6 else np.zeros(3)
            
            # Store velocity data for plotting
            self.velocity_lines['xyz'].append({
                'time': current_time,
                'desired': desired_vel_xyz,
                'actual': actual_vel_xyz
            })
            self.velocity_lines['orientation'].append({
                'time': current_time,
                'desired': desired_vel_orientation,
                'actual': actual_vel_orientation
            })
            
            # Keep only last 100 points to avoid memory issues
            max_points = 100
            if len(self.velocity_lines['xyz']) > max_points:
                self.velocity_lines['xyz'] = self.velocity_lines['xyz'][-max_points:]
                self.velocity_lines['orientation'] = self.velocity_lines['orientation'][-max_points:]
            
            # Clear velocity subplot
            self.vel_ax.clear()
            
            # Extract data for plotting
            times = [point['time'] for point in self.velocity_lines['xyz']]
            if times:
                # Normalize time to start from 0
                start_time = times[0]
                times_normalized = [t - start_time for t in times]
                
                # Plot XYZ velocities
                desired_vx = [point['desired'][0] for point in self.velocity_lines['xyz']]
                desired_vy = [point['desired'][1] for point in self.velocity_lines['xyz']]
                desired_vz = [point['desired'][2] for point in self.velocity_lines['xyz']]
                actual_vx = [point['actual'][0] for point in self.velocity_lines['xyz']]
                actual_vy = [point['actual'][1] for point in self.velocity_lines['xyz']]
                actual_vz = [point['actual'][2] for point in self.velocity_lines['xyz']]
                
                # Plot orientation velocities
                desired_wx = [point['desired'][0] for point in self.velocity_lines['orientation']]
                desired_wy = [point['desired'][1] for point in self.velocity_lines['orientation']]
                desired_wz = [point['desired'][2] for point in self.velocity_lines['orientation']]
                actual_wx = [point['actual'][0] for point in self.velocity_lines['orientation']]
                actual_wy = [point['actual'][1] for point in self.velocity_lines['orientation']]
                actual_wz = [point['actual'][2] for point in self.velocity_lines['orientation']]
                
                # Plot XYZ velocities (only if enabled)
                if self.show_vx:
                    self.vel_ax.plot(times_normalized, desired_vx, 'r-', label='Desired Vx', linewidth=1)
                    self.vel_ax.plot(times_normalized, actual_vx, 'r--', label='Actual Vx', linewidth=1)
                if self.show_vy:
                    self.vel_ax.plot(times_normalized, desired_vy, 'g-', label='Desired Vy', linewidth=1)
                    self.vel_ax.plot(times_normalized, actual_vy, 'g--', label='Actual Vy', linewidth=1)
                if self.show_vz:
                    self.vel_ax.plot(times_normalized, desired_vz, 'b-', label='Desired Vz', linewidth=1)
                    self.vel_ax.plot(times_normalized, actual_vz, 'b--', label='Actual Vz', linewidth=1)
                
                # Plot orientation velocities (angular velocities) - only if enabled
                if self.show_wx:
                    self.vel_ax.plot(times_normalized, desired_wx, 'r:', label='Desired ωx', linewidth=1)
                    self.vel_ax.plot(times_normalized, actual_wx, 'r-.', label='Actual ωx', linewidth=1)
                if self.show_wy:
                    self.vel_ax.plot(times_normalized, desired_wy, 'g:', label='Desired ωy', linewidth=1)
                    self.vel_ax.plot(times_normalized, actual_wy, 'g-.', label='Actual ωy', linewidth=1)
                if self.show_wz:
                    self.vel_ax.plot(times_normalized, desired_wz, 'b:', label='Desired ωz', linewidth=1)
                    self.vel_ax.plot(times_normalized, actual_wz, 'b-.', label='Actual ωz', linewidth=1)
            
            # Setup velocity subplot
            self.vel_ax.set_xlabel('Time (s)')
            self.vel_ax.set_ylabel('Velocity (m/s or rad/s)')
            self.vel_ax.set_title('Velocity Tracking')
            self.vel_ax.grid(True, alpha=0.3)
            self.vel_ax.legend(loc='upper right', fontsize=8)
            
        except Exception as e:
            print(f"⚠️  Velocity plot update failed: {e}")
    
    def _update_orientation_plot(self, desired_orientation: np.ndarray, actual_orientation: np.ndarray):
        """Update the orientation subplot with new orientation data."""
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            import time
            from utils.orientation import process_kuka_orientation
            
            if self.orient_ax is None:
                return
            
            # Get current time for x-axis
            current_time = time.time()
            
            # Process orientations to handle discontinuities
            if desired_orientation is not None:
                desired_processed = process_kuka_orientation(desired_orientation)
            else:
                desired_processed = np.array([np.pi, 0.0, np.pi])  # Neutral
            
            if actual_orientation is not None:
                actual_processed = process_kuka_orientation(actual_orientation)
            else:
                actual_processed = np.array([np.pi, 0.0, np.pi])  # Neutral
            
            # Store orientation data for plotting
            self.orientation_lines['rx'].append({
                'time': current_time,
                'desired': desired_processed[0],
                'actual': actual_processed[0]
            })
            self.orientation_lines['ry'].append({
                'time': current_time,
                'desired': desired_processed[1],
                'actual': actual_processed[1]
            })
            self.orientation_lines['rz'].append({
                'time': current_time,
                'desired': desired_processed[2],
                'actual': actual_processed[2]
            })
            
            # Keep only last 100 points to avoid memory issues
            max_points = 100
            if len(self.orientation_lines['rx']) > max_points:
                self.orientation_lines['rx'] = self.orientation_lines['rx'][-max_points:]
                self.orientation_lines['ry'] = self.orientation_lines['ry'][-max_points:]
                self.orientation_lines['rz'] = self.orientation_lines['rz'][-max_points:]
            
            # Clear orientation subplot
            self.orient_ax.clear()
            
            # Extract data for plotting
            times = [point['time'] for point in self.orientation_lines['rx']]
            if times:
                # Normalize time to start from 0
                start_time = times[0]
                times_normalized = [t - start_time for t in times]
                
                # Plot orientation angles
                desired_rx = [point['desired'] for point in self.orientation_lines['rx']]
                desired_ry = [point['desired'] for point in self.orientation_lines['ry']]
                desired_rz = [point['desired'] for point in self.orientation_lines['rz']]
                actual_rx = [point['actual'] for point in self.orientation_lines['rx']]
                actual_ry = [point['actual'] for point in self.orientation_lines['ry']]
                actual_rz = [point['actual'] for point in self.orientation_lines['rz']]
                
                # Plot orientation angles (only if enabled)
                if self.show_rx:
                    self.orient_ax.plot(times_normalized, desired_rx, 'r-', label='Desired Rx', linewidth=1)
                    self.orient_ax.plot(times_normalized, actual_rx, 'r--', label='Actual Rx', linewidth=1)
                if self.show_ry:
                    self.orient_ax.plot(times_normalized, desired_ry, 'g-', label='Desired Ry', linewidth=1)
                    self.orient_ax.plot(times_normalized, actual_ry, 'g--', label='Actual Ry', linewidth=1)
                if self.show_rz:
                    self.orient_ax.plot(times_normalized, desired_rz, 'b-', label='Desired Rz', linewidth=1)
                    self.orient_ax.plot(times_normalized, actual_rz, 'b--', label='Actual Rz', linewidth=1)
            
            # Setup orientation subplot
            self.orient_ax.set_xlabel('Time (s)')
            self.orient_ax.set_ylabel('Orientation (rad)')
            self.orient_ax.set_title('Orientation Tracking')
            self.orient_ax.grid(True, alpha=0.3)
            self.orient_ax.legend(loc='upper right', fontsize=8)
            
        except Exception as e:
            print(f"⚠️  Orientation plot update failed: {e}")
    
    def _update_commands_plot(self, command: np.ndarray):
        """Update the commands subplot with new command data."""
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            import time
            
            if self.cmd_ax is None:
                return
            
            # Get current time for x-axis
            current_time = time.time()
            
            # Store command data for plotting
            self.command_lines['vx'].append({
                'time': current_time,
                'value': command[0]
            })
            self.command_lines['vy'].append({
                'time': current_time,
                'value': command[1]
            })
            self.command_lines['vz'].append({
                'time': current_time,
                'value': command[2]
            })
            self.command_lines['wx'].append({
                'time': current_time,
                'value': command[3]
            })
            self.command_lines['wy'].append({
                'time': current_time,
                'value': command[4]
            })
            self.command_lines['wz'].append({
                'time': current_time,
                'value': command[5]
            })
            
            # Keep only last 100 points to avoid memory issues
            max_points = 100
            for key in self.command_lines:
                if len(self.command_lines[key]) > max_points:
                    self.command_lines[key] = self.command_lines[key][-max_points:]
            
            # Clear commands subplot
            self.cmd_ax.clear()
            
            # Extract data for plotting
            times = [point['time'] for point in self.command_lines['vx']]
            if times:
                # Normalize time to start from 0
                start_time = times[0]
                times_normalized = [t - start_time for t in times]
                
                # Plot command velocities
                vx = [point['value'] for point in self.command_lines['vx']]
                vy = [point['value'] for point in self.command_lines['vy']]
                vz = [point['value'] for point in self.command_lines['vz']]
                wx = [point['value'] for point in self.command_lines['wx']]
                wy = [point['value'] for point in self.command_lines['wy']]
                wz = [point['value'] for point in self.command_lines['wz']]
                
                # Plot XYZ velocities (only if enabled)
                if self.show_vx:
                    self.cmd_ax.plot(times_normalized, vx, 'r-', label='Vx', linewidth=1)
                if self.show_vy:
                    self.cmd_ax.plot(times_normalized, vy, 'g-', label='Vy', linewidth=1)
                if self.show_vz:
                    self.cmd_ax.plot(times_normalized, vz, 'b-', label='Vz', linewidth=1)
                
                # Plot angular velocities (only if enabled)
                if self.show_wx:
                    self.cmd_ax.plot(times_normalized, wx, 'r:', label='ωx', linewidth=1)
                if self.show_wy:
                    self.cmd_ax.plot(times_normalized, wy, 'g:', label='ωy', linewidth=1)
                if self.show_wz:
                    self.cmd_ax.plot(times_normalized, wz, 'b:', label='ωz', linewidth=1)
            
            # Setup commands subplot
            self.cmd_ax.set_xlabel('Time (s)')
            self.cmd_ax.set_ylabel('Command Velocity (m/s or rad/s)')
            self.cmd_ax.set_title('Commands Sent to KUKA')
            self.cmd_ax.grid(True, alpha=0.3)
            self.cmd_ax.legend(loc='upper right', fontsize=8)
            
        except Exception as e:
            print(f"⚠️  Commands plot update failed: {e}")
    
    def _update_layout(self):
        """Update the plot layout based on current visibility settings."""
        try:
            import matplotlib.pyplot as plt
            import config
            
            # Clear the figure
            self.fig.clear()
            
            # Recreate subplots based on current settings
            # Determine layout based on which charts are enabled
            charts_enabled = sum([self.show_velocity, self.show_orientation, self.show_commands])
            
            if charts_enabled == 3:
                # All three charts
                gs = self.fig.add_gridspec(4, 1, height_ratios=[2, 1, 1, 1])
                self.ax = self.fig.add_subplot(gs[0], projection='3d')
                self.vel_ax = self.fig.add_subplot(gs[1]) if self.show_velocity else None
                self.orient_ax = self.fig.add_subplot(gs[2]) if self.show_orientation else None
                self.cmd_ax = self.fig.add_subplot(gs[3]) if self.show_commands else None
            elif charts_enabled == 2:
                # Two charts
                gs = self.fig.add_gridspec(3, 1, height_ratios=[2, 1, 1])
                self.ax = self.fig.add_subplot(gs[0], projection='3d')
                
                # Determine which two charts to show
                chart_idx = 1
                if self.show_velocity:
                    self.vel_ax = self.fig.add_subplot(gs[chart_idx])
                    chart_idx += 1
                else:
                    self.vel_ax = None
                    
                if self.show_orientation:
                    self.orient_ax = self.fig.add_subplot(gs[chart_idx])
                    chart_idx += 1
                else:
                    self.orient_ax = None
                    
                if self.show_commands:
                    self.cmd_ax = self.fig.add_subplot(gs[chart_idx])
                    chart_idx += 1
                else:
                    self.cmd_ax = None
            elif charts_enabled == 1:
                # One chart
                gs = self.fig.add_gridspec(2, 1, height_ratios=[2, 1])
                self.ax = self.fig.add_subplot(gs[0], projection='3d')
                
                if self.show_velocity:
                    self.vel_ax = self.fig.add_subplot(gs[1])
                    self.orient_ax = None
                    self.cmd_ax = None
                elif self.show_orientation:
                    self.vel_ax = None
                    self.orient_ax = self.fig.add_subplot(gs[1])
                    self.cmd_ax = None
                elif self.show_commands:
                    self.vel_ax = None
                    self.orient_ax = None
                    self.cmd_ax = self.fig.add_subplot(gs[1])
            else:
                # No charts, just position
                self.ax = self.fig.add_subplot(111, projection='3d')
                self.vel_ax = None
                self.orient_ax = None
                self.cmd_ax = None
            
            # Reset fixed axis limits
            self.ax.set_xlim(config.POSITION_LIMITS['x_min'], config.POSITION_LIMITS['x_max'])
            self.ax.set_ylim(config.POSITION_LIMITS['y_min'], config.POSITION_LIMITS['y_max'])
            self.ax.set_zlim(config.POSITION_LIMITS['z_min'], config.POSITION_LIMITS['z_max'])
            
            self.ax.set_xlabel('X (m)')
            self.ax.set_ylabel('Y (m)')
            self.ax.set_zlabel('Z (m)')
            self.ax.set_title('KUKA Trajectory Execution - Position View')
            
            # Setup velocity subplot only if enabled
            if self.show_velocity and self.vel_ax is not None:
                self.vel_ax.set_xlabel('Time (s)')
                self.vel_ax.set_ylabel('Velocity (m/s or rad/s)')
                self.vel_ax.set_title('Velocity Tracking')
                self.vel_ax.grid(True, alpha=0.3)
            
            # Setup orientation subplot only if enabled
            if self.show_orientation and self.orient_ax is not None:
                self.orient_ax.set_xlabel('Time (s)')
                self.orient_ax.set_ylabel('Orientation (rad)')
                self.orient_ax.set_title('Orientation Tracking')
                self.orient_ax.grid(True, alpha=0.3)
            
            # Setup commands subplot only if enabled
            if self.show_commands and self.cmd_ax is not None:
                self.cmd_ax.set_xlabel('Time (s)')
                self.cmd_ax.set_title('Commands Sent to KUKA')
                self.cmd_ax.grid(True, alpha=0.3)
            
            # Re-add workspace boundaries
            self._plot_workspace_boundaries()
            
            # Re-add buttons
            self._add_control_buttons()
            
        except Exception as e:
            print(f"⚠️  Layout update failed: {e}")
    
    def update_plot(self, desired_pos: np.ndarray, actual_pos: np.ndarray, 
                   desired_vel: np.ndarray = None, actual_vel: np.ndarray = None,
                   trajectory_points: List[np.ndarray] = None,
                   desired_orientation: np.ndarray = None, actual_orientation: np.ndarray = None,
                   command: np.ndarray = None):
        """Update the plot with new data while maintaining fixed view."""
        try:
            import matplotlib.pyplot as plt
            import config
            import numpy as np
            
            if self.ax is None:
                return
            
            # Check if layout needs to be updated
            if self.layout_changed:
                self._update_layout()
                self.layout_changed = False
            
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
            
            # Add velocity information to title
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
            
            # Draw orientation arrows if orientation data is provided and not in position-only mode
            if not self.show_position_only:
                arrow_length = 0.05  # 5cm arrow length
                
                # Default neutral orientation if not provided
                neutral_orientation = np.array([np.pi, 0.0, np.pi])  # rx=π, ry=0, rz=π (processed)
                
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
            
            # Update velocity subplot
            if self.vel_ax is not None and desired_vel is not None and actual_vel is not None:
                self._update_velocity_plot(desired_vel, actual_vel)
            
            # Update orientation subplot
            if self.orient_ax is not None and desired_orientation is not None and actual_orientation is not None:
                self._update_orientation_plot(desired_orientation, actual_orientation)
            
            # Update commands subplot
            if self.cmd_ax is not None and command is not None:
                self._update_commands_plot(command)
            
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