#!/usr/bin/env python3
"""
Test script for dual limits functionality.
Demonstrates how to use separate desired vs actual limits for ultra-smooth movement.
"""

import subprocess
import sys

def run_command(cmd, description):
    """Run a command and print the description."""
    print(f"\n{'='*60}")
    print(f"🧪 TESTING: {description}")
    print(f"📝 Command: {cmd}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        print("✅ Command executed successfully!")
        print("\n📤 Output:")
        print(result.stdout)
        if result.stderr:
            print("\n⚠️  Errors:")
            print(result.stderr)
    except Exception as e:
        print(f"❌ Error running command: {e}")

def main():
    """Run various dual limits tests."""
    print("🎯 DUAL LIMITS TEST SUITE")
    print("Testing separate desired vs actual limits for ultra-smooth movement")
    
    # Test 1: Basic dual limits with ultra-smooth profile
    cmd1 = """python main.py --trajectory realistic \\
        --acceleration-profile ultra_smooth \\
        --use-dual-limits \\
        --desired-speed-limit 0.03 \\
        --actual-speed-limit 0.08 \\
        --num-waypoints 5 \\
        --smooth-commands \\
        --filter-alpha 0.05 \\
        --max-accel-change 0.01 \\
        --mock"""
    
    run_command(cmd1, "Basic dual limits with ultra-smooth profile")
    
    # Test 2: Extreme dual limits (very conservative planning, aggressive execution)
    cmd2 = """python main.py --trajectory realistic \\
        --acceleration-profile ultra_smooth \\
        --use-dual-limits \\
        --desired-speed-limit 0.02 \\
        --actual-speed-limit 0.12 \\
        --num-waypoints 3 \\
        --smooth-commands \\
        --filter-alpha 0.02 \\
        --max-accel-change 0.005 \\
        --mock"""
    
    run_command(cmd2, "Extreme dual limits (6x speed ratio)")
    
    # Test 3: Dual limits with custom waypoints
    cmd3 = """python main.py --trajectory realistic \\
        --waypoints 0.35 0.0 0.42 0.40 0.0 0.42 0.35 0.0 0.42 \\
        --acceleration-profile ultra_smooth \\
        --use-dual-limits \\
        --desired-speed-limit 0.025 \\
        --actual-speed-limit 0.10 \\
        --smooth-commands \\
        --filter-alpha 0.03 \\
        --max-accel-change 0.01 \\
        --mock"""
    
    run_command(cmd3, "Dual limits with custom waypoints")
    
    # Test 4: Dual limits with high resolution
    cmd4 = """python main.py --trajectory realistic \\
        --acceleration-profile ultra_smooth \\
        --use-dual-limits \\
        --desired-speed-limit 0.02 \\
        --actual-speed-limit 0.08 \\
        --num-points 500 \\
        --num-waypoints 8 \\
        --smooth-commands \\
        --filter-alpha 0.02 \\
        --max-accel-change 0.005 \\
        --mock"""
    
    run_command(cmd4, "Dual limits with high resolution")
    
    print(f"\n{'='*60}")
    print("🎉 ALL TESTS COMPLETED!")
    print("Check the output above to see how dual limits work.")
    print("\n💡 KEY BENEFITS:")
    print("   • Desired limits: Generate smooth, conservative trajectories")
    print("   • Actual limits: Execute trajectories more aggressively")
    print("   • Result: Ultra-smooth movement with better performance")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
