"""
Main entry point for KUKA motion control system.
Runs trajectory execution with safety monitoring.
"""

import argparse
import sys
import time
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

import config
from core.trajectory import Trajectory, TrajectoryGenerator
from core.controller import ControlLoop
from interface.kuka_interface import KUKAInterface, MockKUKAInterface
from utils.logger import DataLogger, RealTimePlotter


def create_trajectory(**kwargs) -> Trajectory:
    """Create realistic KUKA movement trajectory."""
    
    # Extract parameters for realistic trajectory
    waypoints = kwargs.get('waypoints', [])
    num_points = kwargs.get('num_points', 200)
    return_home = kwargs.get('return_home', True)
    num_waypoints = kwargs.get('num_waypoints', 5)
    roughness = kwargs.get('roughness', 0.0)
    speed_factor = kwargs.get('speed_factor', 1.0)
    speed_limit = kwargs.get('speed_limit', 0.1)
    orientation_change_interval = kwargs.get('orientation_change_interval', 0)
    
    # Get dual limits if available - these should override the regular speed_limit
    desired_speed_limit = kwargs.get('desired_speed_limit', None)
    desired_accel_limit = kwargs.get('desired_accel_limit', None)
    
    # If dual limits are enabled, use desired_speed_limit for trajectory planning
    if desired_speed_limit is not None:
        # Use desired speed limit for trajectory planning (conservative)
        planning_speed_limit = desired_speed_limit
    else:
        # Fall back to regular speed_limit
        planning_speed_limit = speed_limit
    
    print(f"🔍 DEBUG: Passing to realistic_kuka_movement:")
    print(f"   speed_limit parameter: {planning_speed_limit:.3f} m/s")
    if desired_speed_limit is not None:
        print(f"   desired_speed_limit parameter: {desired_speed_limit:.3f} m/s")
    else:
        print(f"   desired_speed_limit parameter: None")
    
    return TrajectoryGenerator.realistic_kuka_movement(
        waypoints, num_points, return_home,
        num_waypoints, roughness, speed_factor, planning_speed_limit, orientation_change_interval,
        desired_speed_limit, desired_accel_limit
    )


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="KUKA Motion Control System - Realistic Trajectories Only")
    parser.add_argument("--mock", "-m", action="store_true",
                       help="Use mock KUKA interface for testing")
    parser.add_argument("--no-logging", action="store_true",
                       help="Disable data logging")
    parser.add_argument("--no-plotting", action="store_true",
                       help="Disable real-time plotting")
    parser.add_argument("--show-velocity", action="store_true",
                       help="Show velocity tracking chart")
    parser.add_argument("--show-orientation", action="store_true",
                       help="Show orientation tracking chart")
    parser.add_argument("--show-position-only", action="store_true",
                       help="Show only position plot (no orientation arrows)")
    parser.add_argument("--show-commands", action="store_true",
                       help="Show commands sent to KUKA chart")
    parser.add_argument("--test-connection", action="store_true",
                       help="Test KUKA connection only")
    parser.add_argument("--waypoints", nargs='+', type=float, 
                       help="Waypoints for realistic trajectory (x1 y1 z1 x2 y2 z2 ...)")

    parser.add_argument("--num-points", type=int, default=200,
                       help="Number of trajectory points to generate")
    parser.add_argument("--no-return-home", action="store_true",
                       help="Don't return to home position after realistic trajectory")
    parser.add_argument("--num-waypoints", type=int, default=5,
                       help="Number of random waypoints to generate (if no waypoints provided)")
    parser.add_argument("--roughness", type=float, default=0.0,
                       help="Movement roughness (0.0 = smooth, 1.0 = very rough)")
    parser.add_argument("--speed-factor", type=float, default=1.0,
                       help="Speed multiplier (0.5 = slow, 1.0 = normal, 2.0 = fast)")
    parser.add_argument("--speed-limit", type=float, default=0.1,
                       help="Maximum velocity in m/s (0.05 = slow, 0.1 = normal, 0.2 = fast)")
    parser.add_argument("--orientation-change-interval", type=int, default=0,
                       help="Change rx/ry orientation every N waypoints (0 = no change)")
    
    # PID control parameters
    parser.add_argument("--kp-pos", nargs=3, type=float, 
                       help="Position control proportional gains [x y z]")
    parser.add_argument("--ki-pos", nargs=3, type=float, 
                       help="Position control integral gains [x y z]")
    parser.add_argument("--kd-pos", nargs=3, type=float, 
                       help="Position control derivative gains [x y z]")
    parser.add_argument("--kp-orient", nargs=3, type=float, 
                       help="Orientation control proportional gains [rx ry rz]")
    parser.add_argument("--ki-orient", nargs=3, type=float, 
                       help="Orientation control integral gains [rx ry rz]")
    parser.add_argument("--kd-orient", nargs=3, type=float, 
                       help="Orientation control derivative gains [rx ry rz]")
    
    # Dual limits control
    parser.add_argument("--use-dual-limits", action="store_true",
                       help="Use separate desired (conservative) and actual (aggressive) limits")
    parser.add_argument("--desired-speed-limit", type=float, default=None,
                       help="Desired speed limit for trajectory planning (conservative)")
    parser.add_argument("--actual-speed-limit", type=float, default=None,
                       help="Actual speed limit for execution (aggressive)")
    parser.add_argument("--desired-accel-limit", type=float, default=None,
                       help="Desired acceleration limit for trajectory planning (conservative)")
    parser.add_argument("--actual-accel-limit", type=float, default=None,
                       help="Actual acceleration limit for execution (aggressive)")
    
    args = parser.parse_args()
    
    # Initialize trajectory kwargs
    trajectory_kwargs = {}
    
    # Handle dual limits FIRST (priority over regular speed_limit)
    if args.use_dual_limits:
        # Use desired speed limit for trajectory planning (conservative)
        if args.desired_speed_limit is not None:
            trajectory_kwargs['speed_limit'] = args.desired_speed_limit
            trajectory_kwargs['desired_speed_limit'] = args.desired_speed_limit
        else:
            # Use config default if no desired limit specified
            trajectory_kwargs['speed_limit'] = config.DESIRED_MAX_VELOCITY[0]
            trajectory_kwargs['desired_speed_limit'] = config.DESIRED_MAX_VELOCITY[0]
        
        # Store desired acceleration limit for trajectory planning
        if args.desired_accel_limit is not None:
            trajectory_kwargs['desired_accel_limit'] = args.desired_accel_limit
        else:
            # Use config default if no desired limit specified
            trajectory_kwargs['desired_accel_limit'] = config.DESIRED_MAX_ACCELERATION[0]
        
        # Store actual speed limit for controller (will be handled in controller)
        if args.actual_speed_limit is not None:
            trajectory_kwargs['actual_speed_limit'] = args.actual_speed_limit
        else:
            # Use config default if no actual limit specified
            trajectory_kwargs['actual_speed_limit'] = config.MAX_VELOCITY[0]
        
        # Store actual acceleration limit for controller (will be handled in controller)
        if args.actual_accel_limit is not None:
            trajectory_kwargs['actual_accel_limit'] = args.actual_accel_limit
        else:
            # Use config default if no actual limit specified
            trajectory_kwargs['actual_accel_limit'] = config.MAX_ACCELERATION[0]
    else:
        # Fall back to regular speed_limit if dual limits not enabled
        if hasattr(args, 'speed_limit'):
            trajectory_kwargs['speed_limit'] = args.speed_limit
    
    # Add PID control parameters
    pid_gains = {}
    if args.kp_pos:
        pid_gains['kp_pos'] = np.array(args.kp_pos)
    if args.ki_pos:
        pid_gains['ki_pos'] = np.array(args.ki_pos)
    if args.kd_pos:
        pid_gains['kd_pos'] = np.array(args.kd_pos)
    if args.kp_orient:
        pid_gains['kp_orient'] = np.array(args.kp_orient)
    if args.ki_orient:
        pid_gains['ki_orient'] = np.array(args.ki_orient)
    if args.kd_orient:
        pid_gains['kd_orient'] = np.array(args.kd_orient)
    
    print("🤖 KUKA Motion Control System - Realistic Trajectories")
    print("=" * 50)
    
    # Show dual limits info if enabled
    if args.use_dual_limits:
        print("🎯 DUAL LIMITS MODE ENABLED:")
        desired_speed = args.desired_speed_limit or config.DESIRED_MAX_VELOCITY[0]
        actual_speed = args.actual_speed_limit or config.MAX_VELOCITY[0]
        desired_accel = args.desired_accel_limit or config.DESIRED_MAX_ACCELERATION[0]
        actual_accel = args.actual_accel_limit or config.MAX_ACCELERATION[0]
        print(f"   📐 Planning: {desired_speed:.3f} m/s, {desired_accel:.3f} m/s² (conservative)")
        print(f"   🚀 Execution: {actual_speed:.3f} m/s, {actual_accel:.3f} m/s² (aggressive)")
        print(f"   📈 Speed ratio: {actual_speed/desired_speed:.1f}x")
        print(f"   📈 Acceleration ratio: {actual_accel/desired_accel:.1f}x")
        print()
    
    # Create KUKA interface
    if args.mock:
        print("🧪 Using MOCK KUKA interface")
        kuka_interface = MockKUKAInterface()
    else:
        print("🔌 Using REAL KUKA interface")
        kuka_interface = KUKAInterface()
    
    # Test connection if requested
    if args.test_connection:
        print("🔍 Testing KUKA connection...")
        if kuka_interface.test_connection():
            print("✅ Connection test successful!")
        else:
            print("❌ Connection test failed!")
        return
    
    # Create trajectory
    print(f"📐 Creating realistic trajectory...")
    
    # Handle realistic trajectory parameters
    print(f"🔍 DEBUG: Realistic trajectory kwargs:")
    print(f"   trajectory_kwargs['speed_limit']: {trajectory_kwargs.get('speed_limit')}")
    print(f"   trajectory_kwargs['desired_speed_limit']: {trajectory_kwargs.get('desired_speed_limit')}")
    print(f"   trajectory_kwargs['desired_accel_limit']: {trajectory_kwargs.get('desired_accel_limit')}")
    
    if args.waypoints:
        # Convert waypoints from flat list to list of [x, y, z] coordinates
        waypoints = []
        for i in range(0, len(args.waypoints), 3):
            if i + 2 < len(args.waypoints):
                waypoints.append([args.waypoints[i], args.waypoints[i+1], args.waypoints[i+2]])
        
        trajectory_kwargs.update({
            'waypoints': waypoints,
            'num_points': args.num_points,
            'return_home': not args.no_return_home,
            'roughness': args.roughness,
            'speed_factor': args.speed_factor,
            'orientation_change_interval': args.orientation_change_interval,
            # Note: speed_limit is already set by dual limits logic above
            'desired_speed_limit': trajectory_kwargs.get('desired_speed_limit'),
            'desired_accel_limit': trajectory_kwargs.get('desired_accel_limit')
        })
    else:
        # Generate random waypoints
        trajectory_kwargs.update({
            'waypoints': None,  # Will generate random waypoints
            'num_points': args.num_points,
            'return_home': not args.no_return_home,
            'num_waypoints': args.num_waypoints,
            'roughness': args.roughness,
            'speed_factor': args.speed_factor,
            'orientation_change_interval': args.orientation_change_interval,
            # Note: speed_limit is already set by dual limits logic above
            'desired_speed_limit': trajectory_kwargs.get('desired_speed_limit'),
            'desired_accel_limit': trajectory_kwargs.get('desired_accel_limit')
        })
    
    trajectory = create_trajectory(**trajectory_kwargs)
    print(f"✅ Trajectory created: realistic, duration: {trajectory.duration:.1f}s")
    
    # Show what limits were actually used
    if 'speed_limit' in trajectory_kwargs:
        print(f"📐 Trajectory using speed limit: {trajectory_kwargs['speed_limit']:.3f} m/s")
    if args.use_dual_limits and 'desired_speed_limit' in trajectory_kwargs and trajectory_kwargs['desired_speed_limit'] is not None:
        print(f"📐 Trajectory using desired speed limit: {trajectory_kwargs['desired_speed_limit']:.3f} m/s")
    if args.use_dual_limits and 'desired_accel_limit' in trajectory_kwargs and trajectory_kwargs['desired_accel_limit'] is not None:
        print(f"📐 Trajectory using desired acceleration limit: {trajectory_kwargs['desired_accel_limit']:.3f} m/s²")
    if args.use_dual_limits and 'actual_speed_limit' in trajectory_kwargs and trajectory_kwargs['actual_speed_limit'] is not None:
        print(f"🚀 Controller will use actual speed limit: {trajectory_kwargs['actual_speed_limit']:.3f} m/s")
    if args.use_dual_limits and 'actual_accel_limit' in trajectory_kwargs and trajectory_kwargs['actual_accel_limit'] is not None:
        print(f"🚀 Controller will use actual acceleration limit: {trajectory_kwargs['actual_accel_limit']:.3f} m/s²")
    
    # Initialize logging and plotting
    logger = None
    plotter = None
    
    if not args.no_logging and config.LOG_ENABLED:
        logger = DataLogger()
        logger.start_logging("realistic")
    
    if not args.no_plotting:
        plotter = RealTimePlotter(
            show_velocity=args.show_velocity,
            show_orientation=args.show_orientation,
            show_position_only=args.show_position_only,
            show_commands=args.show_commands
        )
        plotter.setup_plot()
    
    # Create control loop with PID control
    control_loop = ControlLoop(
        trajectory, 
        kuka_interface,
        pid_gains=pid_gains
    )
    
    try:
        # Connect to KUKA
        if not kuka_interface.connect():
            print("❌ Failed to connect to KUKA")
            return
        
        print("🚀 Starting trajectory execution...")
        print("Press Ctrl+C to stop")
        
        # Run control loop
        control_loop.start()
        
        while control_loop.step():
            # Get current state for logging/plotting
            current_time = time.time() - control_loop.start_time
            desired_state = trajectory.get_full_state(current_time)
            actual_feedback = kuka_interface.get_feedback()
            
            if logger and actual_feedback:
                # Get the command from the controller for logging
                command = control_loop.controller.compute_command(
                    desired_state, 
                    actual_feedback['position'][:3], 
                    config.DT, 
                    actual_feedback['position'][3:6] if len(actual_feedback['position']) >= 6 else None
                )
                logger.log_data(desired_state, actual_feedback, command)
            
            if plotter and actual_feedback:
                # Extract orientation data (if available)
                desired_orientation = desired_state.get('orientation')
                
                # Extract position and orientation from actual feedback
                actual_position = actual_feedback['position'][:3]  # Only xyz position
                actual_orientation = actual_feedback['position'][3:6]  # roll, pitch, yaw
                
                # Combine desired velocities (position + orientation)
                desired_velocity_xyz = desired_state.get('velocity', np.zeros(3))
                desired_velocity_orientation = desired_state.get('angular_velocity', np.zeros(3))
                desired_velocity_full = np.concatenate([desired_velocity_xyz, desired_velocity_orientation])
                
                # Combine actual velocities (position + orientation)
                actual_velocity_xyz = actual_feedback.get('velocity', np.zeros(3))
                # For orientation velocity, we'll use zeros since KUKA doesn't provide it
                actual_velocity_orientation = np.zeros(3)
                actual_velocity_full = np.concatenate([actual_velocity_xyz, actual_velocity_orientation])
                
                plotter.update_plot(
                    desired_state['position'],
                    actual_position,
                    desired_velocity_full,
                    actual_velocity_full,
                    desired_orientation=desired_orientation,
                    actual_orientation=actual_orientation,
                    command=command
                )
            
            time.sleep(config.DT)
        
        print("✅ Trajectory execution completed")
        
    except KeyboardInterrupt:
        print("\n⚠️  Emergency stop requested!")
        kuka_interface.send_command(np.zeros(6))
    
    except Exception as e:
        print(f"❌ Error during execution: {e}")
        kuka_interface.send_command(np.zeros(6))
    
    finally:
        # SAFETY: Always send zero command before cleanup
        print("🛑 Sending final stop command...")
        try:
            kuka_interface.send_command(np.zeros(6))
        except Exception as e:
            print(f"⚠️  Warning: Could not send final stop command: {e}")
        
        # Cleanup
        if logger:
            logger.stop_logging()
        
        if plotter:
            plotter.close_plot()
        
        kuka_interface.disconnect()
        print("🔌 Disconnected from KUKA")


if __name__ == "__main__":
    main() 