"""
Test to show the difference between full safe zone and padded zone.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import config

def show_zone_comparison():
    """Show the difference between full safe zone and padded zone."""
    
    print("🎯 Zone Comparison:")
    print("=" * 50)
    
    # Full safe zone (what cube trajectory tries to use)
    print("📏 FULL SAFE ZONE (Cube trajectory targets):")
    print(f"  X: [{config.POSITION_LIMITS['x_min']:.3f}, {config.POSITION_LIMITS['x_max']:.3f}]")
    print(f"  Y: [{config.POSITION_LIMITS['y_min']:.3f}, {config.POSITION_LIMITS['y_max']:.3f}]")
    print(f"  Z: [{config.POSITION_LIMITS['z_min']:.3f}, {config.POSITION_LIMITS['z_max']:.3f}]")
    
    # Padded zone (what safety system allows)
    PADDING = config.SAFETY_PADDING
    padded_x_min = config.POSITION_LIMITS['x_min'] + PADDING
    padded_x_max = config.POSITION_LIMITS['x_max'] - PADDING
    padded_y_min = config.POSITION_LIMITS['y_min'] + PADDING
    padded_y_max = config.POSITION_LIMITS['y_max'] - PADDING
    padded_z_min = config.POSITION_LIMITS['z_min'] + PADDING
    padded_z_max = config.POSITION_LIMITS['z_max'] - PADDING
    
    print(f"\n🛡️  PADDED ZONE (Safety system allows):")
    print(f"  X: [{padded_x_min:.3f}, {padded_x_max:.3f}]")
    print(f"  Y: [{padded_y_min:.3f}, {padded_y_max:.3f}]")
    print(f"  Z: [{padded_z_min:.3f}, {padded_z_max:.3f}]")
    
    # Calculate differences
    x_diff = (config.POSITION_LIMITS['x_max'] - config.POSITION_LIMITS['x_min']) - (padded_x_max - padded_x_min)
    y_diff = (config.POSITION_LIMITS['y_max'] - config.POSITION_LIMITS['y_min']) - (padded_y_max - padded_y_min)
    z_diff = (config.POSITION_LIMITS['z_max'] - config.POSITION_LIMITS['z_min']) - (padded_z_max - padded_z_min)
    
    print(f"\n📊 DIFFERENCES:")
    print(f"  Padding: {PADDING:.3f}m ({PADDING*100:.1f}cm)")
    print(f"  X reduction: {x_diff:.3f}m")
    print(f"  Y reduction: {y_diff:.3f}m")
    print(f"  Z reduction: {z_diff:.3f}m")
    
    print(f"\n🏠 Home position: {config.HOME_POSITION}")
    print(f"✅ Home is within padded zone: {padded_x_min <= config.HOME_POSITION[0] <= padded_x_max and padded_y_min <= config.HOME_POSITION[1] <= padded_y_max and padded_z_min <= config.HOME_POSITION[2] <= padded_z_max}")

if __name__ == "__main__":
    show_zone_comparison() 