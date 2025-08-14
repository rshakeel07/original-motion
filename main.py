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


def create_trajectory(trajectory_type: str, **kwargs) -> Trajectory:
    """Create trajectory based on type and parameters."""
    
    # Get speed limit if provided
    speed_limit = kwargs.get('speed_limit', None)
    
    if trajectory_type == "line":
        start_pos = kwargs.get('start_pos', [0.0, 0.0, 0.0])
        end_pos = kwargs.get('end_pos', [0.2, 0.0, 0.0])
        duration = kwargs.get('duration', 5.0)
        return TrajectoryGenerator.line_trajectory(start_pos, end_pos, duration, speed_limit=speed_limit)
    
    elif trajectory_type == "circle":
        center = kwargs.get('center', config.HOME_POSITION)  # Home position
        radius = kwargs.get('radius', 0.02)  # Small radius for safety
        duration = kwargs.get('duration', 10.0)
        return TrajectoryGenerator.circle_trajectory(center, radius, duration, speed_limit=speed_limit)
    
    elif trajectory_type == "square":
        center = kwargs.get('center', config.HOME_POSITION)  # Home position
        side_length = kwargs.get('side_length', 0.04)  # Small square for safety
        duration = kwargs.get('duration', 15.0)
        return TrajectoryGenerator.square_trajectory(center, side_length, duration)
    
    elif trajectory_type == "infinity":
        center = kwargs.get('center', config.HOME_POSITION)  # Home position
        width = kwargs.get('width', 0.06)  # Width of infinity shape
        height = kwargs.get('height', 0.04)  # Height of infinity shape
        duration = kwargs.get('duration', 20.0)
        return TrajectoryGenerator.infinity_trajectory(center, width, height, duration)
    
    elif trajectory_type == "cube":
        duration = kwargs.get('duration', 30.0)  # Longer duration for 10 waypoints
        return TrajectoryGenerator.cube_corners_trajectory(duration)
    
    elif trajectory_type == "dvd":
        duration = kwargs.get('duration', 20.0)  # DVD bouncing duration
        speed = kwargs.get('speed', 0.1)  # Bouncing speed
        return TrajectoryGenerator.dvd_bounce_trajectory(duration, speed)
    
    elif trajectory_type == "orientation":
        duration = kwargs.get('duration', 10.0)  # Orientation test duration
        return TrajectoryGenerator.orientation_test_trajectory(duration)
    
    elif trajectory_type == "ry_test":
        duration = kwargs.get('duration', 5.0)  # ry test duration
        return TrajectoryGenerator.ry_test_trajectory(duration)
    
    elif trajectory_type == "rx_test":
        duration = kwargs.get('duration', 5.0)  # rx test duration
        return TrajectoryGenerator.rx_test_trajectory(duration)
    
    elif trajectory_type == "orientation_circle":
        duration = kwargs.get('duration', 10.0)  # orientation circle duration
        return TrajectoryGenerator.orientation_circle_trajectory(duration)
    
    elif trajectory_type == "rz_test":
        duration = kwargs.get('duration', 10.0)  # rz test duration
        return TrajectoryGenerator.rz_test_trajectory(duration)
    
    elif trajectory_type == "realistic":
        waypoints = kwargs.get('waypoints', [])
        acceleration_profile = kwargs.get('acceleration_profile', 'smooth')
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
            waypoints, acceleration_profile, num_points, return_home,
            num_waypoints, roughness, speed_factor, planning_speed_limit, orientation_change_interval,
            desired_speed_limit, desired_accel_limit
        )
    
    else:
        raise ValueError(f"Unknown trajectory type: {trajectory_type}")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="KUKA Motion Control System")
    parser.add_argument("--trajectory", "-t", default="circle", 
                       choices=["line", "circle", "square", "infinity", "cube", "dvd", "orientation", "ry_test", "rx_test", "orientation_circle", "rz_test", "realistic"],
                       help="Trajectory type to execute")
    parser.add_argument("--mock", "-m", action="store_true",
                       help="Use mock KUKA interface for testing")
    parser.add_argument("--duration", "-d", type=float, default=None,
                       help="Override trajectory duration")
    parser.add_argument("--radius", "-r", type=float, default=0.02,
                       help="Circle radius (for circle trajectory)")
    parser.add_argument("--side-length", "-s", type=float, default=0.04,
                       help="Square side length (for square trajectory)")
    parser.add_argument("--width", "-w", type=float, default=0.06,
                       help="Infinity shape width (for infinity trajectory)")
    parser.add_argument("--height", "-ht", type=float, default=0.04,
                       help="Infinity shape height (for infinity trajectory)")
    parser.add_argument("--speed", type=float, default=0.1,
                       help="Movement speed in m/s (for DVD trajectory)")
    parser.add_argument("--start-pos", nargs=3, type=float, 
                       default=config.HOME_POSITION,
                       help="Start position [x y z] (for line trajectory)")
    parser.add_argument("--end-pos", nargs=3, type=float,
                       default=[config.HOME_POSITION[0] + 0.02, config.HOME_POSITION[1], config.HOME_POSITION[2]],  # Home + 0.02m in X
                       help="End position [x y z] (for line trajectory)")
    parser.add_argument("--center", nargs=3, type=float,
                       default=config.HOME_POSITION,
                       help="Center position [x y z] (for circle/square/infinity)")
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
    parser.add_argument("--acceleration-profile", choices=["smooth", "ultra_smooth", "jerky", "stop_go"], 
                       default="smooth", help="Acceleration profile for realistic trajectory")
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
    
    # Command smoothing parameters
    parser.add_argument("--smooth-commands", action="store_true",
                       help="Enable command smoothing for smoother acceleration")
    parser.add_argument("--filter-alpha", type=float, default=0.3,
                       help="Command smoothing factor (0.1 = very smooth, 0.9 = less smooth)")
    parser.add_argument("--max-accel-change", type=float, default=0.05,
                       help="Maximum acceleration change per step (m/s²)")
    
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
    
    # Add command smoothing parameters
    if args.smooth_commands:
        trajectory_kwargs['smooth_commands'] = True
        trajectory_kwargs['filter_alpha'] = args.filter_alpha
        trajectory_kwargs['max_accel_change'] = args.max_accel_change
    
    print("🤖 KUKA Motion Control System")
    print("=" * 40)
    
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
    print(f"📐 Creating {args.trajectory} trajectory...")
    
    # Set default duration if not provided
    if args.duration is None:
        if args.trajectory == "line":
            default_duration = 5.0
        elif args.trajectory == "infinity":
            default_duration = 20.0
        elif args.trajectory == "dvd":
            default_duration = 20.0
        elif args.trajectory == "ry_test":
            default_duration = 5.0
        else:
            default_duration = 10.0
    else:
        default_duration = args.duration
    
        trajectory_kwargs = {
        'center': args.center,
        'radius': args.radius,
        'side_length': args.side_length,
        'width': args.width,
        'height': args.height,
        'speed': args.speed,
        'start_pos': args.start_pos,
        'end_pos': args.end_pos,
        'duration': default_duration
    }
    
    # Handle realistic trajectory parameters
    if args.trajectory == "realistic":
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
                'acceleration_profile': args.acceleration_profile,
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
                'acceleration_profile': args.acceleration_profile,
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
    
    trajectory = create_trajectory(args.trajectory, **trajectory_kwargs)
    print(f"✅ Trajectory created: {args.trajectory}, duration: {trajectory.duration:.1f}s")
    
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
        logger.start_logging(args.trajectory)
    
    if not args.no_plotting:
        plotter = RealTimePlotter(
            show_velocity=args.show_velocity,
            show_orientation=args.show_orientation,
            show_position_only=args.show_position_only,
            show_commands=args.show_commands
        )
        plotter.setup_plot()
    
    # Create control loop with smoothing parameters and dual limits
    control_loop = ControlLoop(
        trajectory, 
        kuka_interface,
        smooth_commands=args.smooth_commands,
        filter_alpha=args.filter_alpha,
        max_accel_change=args.max_accel_change,
        actual_speed_limit=trajectory_kwargs.get('actual_speed_limit'),
        actual_accel_limit=trajectory_kwargs.get('actual_accel_limit')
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