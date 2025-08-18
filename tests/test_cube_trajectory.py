"""
Test script to visualize the cube corner trajectory.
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

def test_cube_trajectory():
    """Test and visualize the cube corner trajectory."""

    # Create cube trajectory
    duration = 30.0
    trajectory = TrajectoryGenerator.cube_corners_trajectory(duration)

    # Sample points for visualization
    times = np.linspace(0, duration, 500)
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
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-', linewidth=2, label='Cube Trajectory')

    # Mark start and end points (home position)
    ax.scatter(positions[0, 0], positions[0, 1], positions[0, 2], c='green', s=150, marker='o', label='Start/End (Home)')

    # Mark the 8 corners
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

    corner_labels = ['BFL', 'BFR', 'BBR', 'BBL', 'TFL', 'TFR', 'TBR', 'TBL']
    for i, (corner, label) in enumerate(zip(corners, corner_labels)):
        ax.scatter(corner[0], corner[1], corner[2], c='red', s=100, marker='s', label=f'Corner {label}')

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
    ax.set_title('Cube Corner Trajectory - Focused Workspace (200mm³)')

    # Set equal aspect ratio for focused workspace
    ax.set_box_aspect([1, 1, 1])
    
    # Optimize view for focused workspace
    ax.view_init(elev=20, azim=45)  # Better viewing angle for focused workspace

    # Add legend
    ax.legend(loc='upper right')

    # Show the plot
    plt.tight_layout()
    plt.show()

    print("✅ Cube trajectory test completed!")
    print(f"Trajectory duration: {duration:.1f}s")
    print(f"Home position: {config.HOME_POSITION}")
    print(f"Workspace bounds: X[{x_min:.3f}, {x_max:.3f}], Y[{y_min:.3f}, {y_max:.3f}], Z[{z_min:.3f}, {z_max:.3f}]")
    print("Corner sequence: Home → BFL → BFR → BBR → BBL → TFL → TFR → TBR → TBL → Home")

if __name__ == "__main__":
    test_cube_trajectory() 