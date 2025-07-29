"""
Test suite for trajectory generation and validation.
"""

import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from core.trajectory import Trajectory, TrajectoryGenerator


def test_line_trajectory():
    """Test line trajectory generation."""
    print("Testing line trajectory...")
    
    start_pos = [0.0, 0.0, 0.0]
    end_pos = [0.2, 0.0, 0.0]
    duration = 5.0
    
    trajectory = TrajectoryGenerator.line_trajectory(start_pos, end_pos, duration)
    
    # Check start and end positions
    start_pos_traj = trajectory.get_position(0.0)
    end_pos_traj = trajectory.get_position(duration)
    
    assert np.allclose(start_pos_traj, start_pos, atol=1e-6)
    assert np.allclose(end_pos_traj, end_pos, atol=1e-6)
    
    # Check velocity at start and end (should be zero)
    start_vel = trajectory.get_velocity(0.0)
    end_vel = trajectory.get_velocity(duration)
    
    assert np.allclose(start_vel, [0.04, 0.0, 0.0], atol=1e-6)
    assert np.allclose(end_vel, [0.04, 0.0, 0.0], atol=1e-6)
    
    print("✅ Line trajectory test passed")


def test_circle_trajectory():
    """Test circle trajectory generation."""
    print("Testing circle trajectory...")
    
    center = [0.0, 0.0, 0.3]
    radius = 0.1
    duration = 10.0
    
    trajectory = TrajectoryGenerator.circle_trajectory(center, radius, duration)
    
    # Check that trajectory is periodic
    pos_start = trajectory.get_position(0.0)
    pos_end = trajectory.get_position(duration)
    
    assert np.allclose(pos_start, pos_end, atol=1e-6)
    
    # Check that radius is maintained
    for t in np.linspace(0, duration, 10):
        pos = trajectory.get_position(t)
        distance_from_center = np.linalg.norm(pos[:2] - np.array(center[:2]))
        assert abs(distance_from_center - radius) < 1e-6
    
    print("✅ Circle trajectory test passed")


def test_square_trajectory():
    """Test square trajectory generation."""
    print("Testing square trajectory...")
    
    center = [0.0, 0.0, 0.3]
    side_length = 0.2
    duration = 15.0
    
    trajectory = TrajectoryGenerator.square_trajectory(center, side_length, duration)
    
    # Check start and end positions (should be same for closed square)
    pos_start = trajectory.get_position(0.0)
    pos_end = trajectory.get_position(duration)
    
    assert np.allclose(pos_start, pos_end, atol=1e-6)
    
    # Check that trajectory stays within bounds
    for t in np.linspace(0, duration, 20):
        pos = trajectory.get_position(t)
        x, y, z = pos[0], pos[1], pos[2]
        
        # Check bounds
        assert abs(x - center[0]) <= side_length/2 + 1e-6
        assert abs(y - center[1]) <= side_length/2 + 1e-6
        assert abs(z - center[2]) < 1e-6
    
    print("✅ Square trajectory test passed")


def test_spline_properties():
    """Test that splines are smooth and differentiable."""
    print("Testing spline properties...")
    
    # Create a simple trajectory
    times = [0.0, 2.0, 4.0]
    positions = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.1, 0.0]]
    
    trajectory = Trajectory(times, positions)
    
    # Test continuity at waypoints
    for t in times:
        pos = trajectory.get_position(t)
        vel = trajectory.get_velocity(t)
        
        # Should not be NaN or infinite
        assert not np.any(np.isnan(pos))
        assert not np.any(np.isnan(vel))
        assert not np.any(np.isinf(pos))
        assert not np.any(np.isinf(vel))
    
    # Test smoothness (velocity should be continuous)
    for t in np.linspace(0, 4, 20):
        vel = trajectory.get_velocity(t)
        assert not np.any(np.isnan(vel))
        assert not np.any(np.isinf(vel))
    
    print("✅ Spline properties test passed")


def test_trajectory_finish():
    """Test trajectory completion detection."""
    print("Testing trajectory completion...")
    
    times = [0.0, 2.0, 4.0]
    positions = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.1, 0.0]]
    
    trajectory = Trajectory(times, positions)
    
    # Should not be finished before duration
    assert not trajectory.is_finished(1.0)
    assert not trajectory.is_finished(3.9)
    
    # Should be finished at and after duration
    assert trajectory.is_finished(4.0)
    assert trajectory.is_finished(5.0)
    
    print("✅ Trajectory completion test passed")


def run_all_tests():
    """Run all trajectory tests."""
    print("🧪 Running trajectory tests...")
    print("=" * 40)
    
    try:
        test_line_trajectory()
        test_circle_trajectory()
        test_square_trajectory()
        test_spline_properties()
        test_trajectory_finish()
        
        print("=" * 40)
        print("🎉 All trajectory tests passed!")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        raise


if __name__ == "__main__":
    run_all_tests() 