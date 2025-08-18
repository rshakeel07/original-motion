"""
Test script to visualize the DVD bounce trajectory.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from core.trajectory import TrajectoryGenerator
import config

def test_dvd_trajectory():
    """Test and visualize the DVD bounce trajectory."""

    # Create DVD trajectory
    duration = 20.0
    speed = 0.1
    trajectory = TrajectoryGenerator.dvd_bounce_trajectory(duration, speed)

    # Sample points for visualization
    times = np.linspace(0, trajectory.duration, 1000)
    positions = []

    for t in times:
        pos = trajectory.get_position(t)
        positions.append(pos)

    positions = np.array(positions)

    # Get workspace boundaries for reference
    x_min, x_max = config.POSITION_LIMITS['x_min'], config.POSITION_LIMITS['x_max']
    y_min, y_max = config.POSITION_LIMITS['y_min'], config.POSITION_LIMITS['y_max']
    z_min, z_max = config.POSITION_LIMITS['z_min'], config.POSITION_LIMITS['z_max']

    # Create 3D plot
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Plot the trajectory
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-', linewidth=2, label='DVD Bounce Path')

    # Mark start and end points
    ax.scatter(positions[0, 0], positions[0, 1], positions[0, 2], c='green', s=150, marker='o', label='Start (Home)')
    ax.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2], c='red', s=150, marker='s', label='End (Home)')

    # Mark home position
    ax.scatter(config.HOME_POSITION[0], config.HOME_POSITION[1], config.HOME_POSITION[2], 
              c='orange', s=200, marker='*', label='Home Position')

    # Plot workspace boundaries
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    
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
    poly3d = Poly3DCollection(faces, alpha=0.1, facecolor='gray', edgecolor='blue', linewidth=1)
    ax.add_collection3d(poly3d)

    # Set labels and title
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('DVD Bounce Trajectory - Random Direction Bouncing')

    # Set equal aspect ratio for focused workspace
    ax.set_box_aspect([1, 1, 1])
    
    # Optimize view for focused workspace
    ax.view_init(elev=20, azim=45)  # Better viewing angle for focused workspace

    # Add legend
    ax.legend(loc='upper right')

    # Show the plot
    plt.tight_layout()
    plt.show()

    print("✅ DVD trajectory test completed!")
    print(f"Trajectory duration: {duration:.1f}s")
    print(f"Bounce speed: {speed:.3f} m/s")
    print(f"Home position: {config.HOME_POSITION}")
    print(f"Workspace bounds: X[{x_min:.3f}, {x_max:.3f}], Y[{y_min:.3f}, {y_max:.3f}], Z[{z_min:.3f}, {z_max:.3f}]")
    print("Features: Random initial direction, boundary bouncing, return to home")

if __name__ == "__main__":
    test_dvd_trajectory() 