"""
Orientation utilities for KUKA robot.
Handles conversion from roll-pitch-yaw to direction vectors and visualization.
"""

import numpy as np
from typing import Tuple, List


def process_kuka_orientation(raw_orientation: np.ndarray) -> np.ndarray:
    """
    Process KUKA orientation data to handle rx discontinuity around ±π.
    
    Args:
        raw_orientation: [rx, ry, rz] in radians
        
    Returns:
        Processed orientation [rx, ry, rz] where:
        - rx: 0 to 2π (neutral = π, right = 0 to π, left = π to 2π)
        - ry: -π to π (neutral = 0, forward = positive, backward = negative)
        - rz: -π (default, no change)
    """
    rx_raw, ry_raw, rz_raw = raw_orientation
    
    # Process rx: add 2π when negative to handle discontinuity around ±π
    rx_processed = rx_raw + (2 * np.pi if rx_raw < 0 else 0)
    
    # ry is already correct: 0 = pointing down, positive = forward, negative = backward
    ry_processed = ry_raw
    
    # Process rz: add 2π when negative to handle discontinuity around ±π
    rz_processed = rz_raw + (2 * np.pi if rz_raw < 0 else 0)
    
    return np.array([rx_processed, ry_processed, rz_processed])


def rpy_to_rotation_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """
    Convert roll-pitch-yaw angles to 3x3 rotation matrix.
    
    Args:
        roll: rotation around x-axis (radians)
        pitch: rotation around y-axis (radians) 
        yaw: rotation around z-axis (radians)
        
    Returns:
        3x3 rotation matrix
    """
    # Individual rotation matrices
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(roll), -np.sin(roll)],
        [0, np.sin(roll), np.cos(roll)]
    ])
    
    Ry = np.array([
        [np.cos(pitch), 0, np.sin(pitch)],
        [0, 1, 0],
        [-np.sin(pitch), 0, np.cos(pitch)]
    ])
    
    Rz = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1]
    ])
    
    # Combined rotation matrix (ZYX convention)
    R = Rz @ Ry @ Rx
    return R


def get_end_effector_direction(orientation: np.ndarray) -> np.ndarray:
    """
    Get the direction vector that the end effector is pointing.
    
    Args:
        orientation: [rx, ry, rz] in radians (processed or raw)
        
    Returns:
        Unit direction vector [x, y, z] pointing in the direction of the end effector
    """
    roll, pitch, yaw = orientation
    
    # Get rotation matrix
    R = rpy_to_rotation_matrix(roll, pitch, yaw)
    
    # End effector typically points along the z-axis of the tool frame
    # For KUKA, this is usually [0, 0, 1] in the tool frame
    tool_z_axis = np.array([0, 0, 1])
    
    # Transform to world frame
    direction = R @ tool_z_axis
    
    return direction


def create_orientation_arrow(position: np.ndarray, orientation: np.ndarray, 
                           arrow_length: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create an arrow showing end effector orientation.
    
    Args:
        position: [x, y, z] position in meters
        orientation: [rx, ry, rz] orientation in radians
        arrow_length: length of the arrow in meters
        
    Returns:
        Tuple of (start_point, end_point) for the arrow
    """
    direction = get_end_effector_direction(orientation)
    
    # Arrow starts at the position
    start_point = position
    
    # Arrow ends at position + direction * length
    end_point = position + direction * arrow_length
    
    return start_point, end_point


def format_orientation_display(raw_orientation: np.ndarray, 
                             processed_orientation: np.ndarray) -> str:
    """
    Create a formatted string for displaying orientation data.
    
    Args:
        raw_orientation: Raw orientation from KUKA
        processed_orientation: Processed orientation
        
    Returns:
        Formatted string for display
    """
    rx_raw, ry_raw, rz_raw = raw_orientation
    rx_proc, ry_proc, rz_proc = processed_orientation
    
    # Get direction vector
    direction = get_end_effector_direction(processed_orientation)
    
    # Format the display
    display = f"""
   Raw Orientation (rx, ry, rz): [{rx_raw:8.4f}, {ry_raw:8.4f}, {rz_raw:8.4f}]
   Processed Orientation (rx, ry, rz): [{rx_proc:8.4f}, {ry_proc:8.4f}, {rz_proc:8.4f}]
   End Effector Direction: [{direction[0]:6.3f}, {direction[1]:6.3f}, {direction[2]:6.3f}]
   Note: rx and rz processed to handle ±π discontinuity (neutral = π)"""
    
    return display 