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
    
    if trajectory_type == "realistic":
        waypoints = kwargs.get('waypoints', [])
        acceleration_profile = kwargs.get('acceleration_profile', 'smooth')
        num_points = kwargs.get('num_points', 200)
        return_home = kwargs.get('return_home', True)
        num_waypoints = kwargs.get('num_waypoints', 5)
        roughness = kwargs.get('roughness', 0.0)
        speed_factor = kwargs.get('speed_factor', 1.0)
        speed_limit = kwargs.get('speed_limit', 0.1)
        acceleration_limit = kwargs.get('acceleration_limit', None)
        orientation_change_interval = kwargs.get('orientation_change_interval', 0)
        return TrajectoryGenerator.realistic_kuka_movement(
            waypoints, acceleration_profile, num_points, return_home,
            num_waypoints, roughness, speed_factor, speed_limit, acceleration_limit, orientation_change_interval
        )
    
    else:
        raise ValueError(f"Unknown trajectory type: {trajectory_type}")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="KUKA Motion Control System")
    parser.add_argument("--trajectory", "-t", default="realistic", 
                       choices=["realistic"],
                       help="Trajectory type to execute")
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
    parser.add_argument("--speed-limit", type=float, default=None,
                       help="Maximum velocity in m/s (if None, uses config default)")
    parser.add_argument("--acceleration-limit", type=float, default=None,
                       help="Maximum acceleration in m/s² (if None, uses config default)")
    parser.add_argument("--orientation-change-interval", type=int, default=0,
                       help="Change rx/ry orientation every N waypoints (0 = no change)")
    
    # Command smoothing parameters
    parser.add_argument("--smooth-commands", action="store_true",
                       help="Enable command smoothing for smoother acceleration")
    parser.add_argument("--filter-alpha", type=float, default=0.3,
                       help="Command smoothing factor (0.1 = very smooth, 0.9 = less smooth)")
    parser.add_argument("--max-accel-change", type=float, default=0.05,
                       help="Maximum acceleration change per step (m/s²)")
    
    args = parser.parse_args()
    
    # Add speed_limit and acceleration_limit to trajectory kwargs for all trajectory types
    trajectory_kwargs = {}
    if hasattr(args, 'speed_limit'):
        trajectory_kwargs['speed_limit'] = args.speed_limit
    if hasattr(args, 'acceleration_limit') and args.acceleration_limit is not None:
        trajectory_kwargs['acceleration_limit'] = args.acceleration_limit
    
    # Add command smoothing parameters
    if args.smooth_commands:
        trajectory_kwargs['smooth_commands'] = True
        trajectory_kwargs['filter_alpha'] = args.filter_alpha
        trajectory_kwargs['max_accel_change'] = args.max_accel_change
    
    print("🤖 KUKA Motion Control System")
    print("=" * 40)
    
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
    
    # Initialize trajectory kwargs
    trajectory_kwargs = {}
    
    # Handle realistic trajectory parameters
    if args.trajectory == "realistic":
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
                'speed_limit': args.speed_limit,
                'acceleration_limit': args.acceleration_limit,
                'orientation_change_interval': args.orientation_change_interval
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
                'speed_limit': args.speed_limit,
                'acceleration_limit': args.acceleration_limit,
                'orientation_change_interval': args.orientation_change_interval
            })
    
    trajectory = create_trajectory(args.trajectory, **trajectory_kwargs)
    print(f"✅ Trajectory created: {args.trajectory}, duration: {trajectory.duration:.1f}s")
    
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
    
    # Create control loop with smoothing parameters
    control_loop = ControlLoop(
        trajectory, 
        kuka_interface,
        smooth_commands=args.smooth_commands,
        filter_alpha=args.filter_alpha,
        max_accel_change=args.max_accel_change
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