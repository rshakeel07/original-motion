# 🎯 Dual Limits for Ultra-Smooth Movement

This system now supports **separate desired vs. actual limits** for achieving ultra-smooth movement with better performance.

## 🚀 How It Works

### **Desired Limits (Conservative)**
- Used by the **trajectory planner** to generate smooth paths
- Lower values = smoother, more conservative trajectories
- Ensures the planned path is very smooth

### **Actual Limits (Aggressive)**
- Used by the **controller** for execution
- Higher values = more aggressive execution
- Allows the robot to follow the smooth path more efficiently

## 📋 Command Line Usage

### **Basic Dual Limits**
```bash
python main.py --trajectory realistic \
    --acceleration-profile ultra_smooth \
    --use-dual-limits \
    --desired-speed-limit 0.03 \
    --actual-speed-limit 0.08
```

### **Extreme Dual Limits (6x Speed Ratio)**
```bash
python main.py --trajectory realistic \
    --acceleration-profile ultra_smooth \
    --use-dual-limits \
    --desired-speed-limit 0.02 \
    --actual-speed-limit 0.12 \
    --smooth-commands \
    --filter-alpha 0.02
```

### **Dual Limits with Custom Waypoints**
```bash
python main.py --trajectory realistic \
    --waypoints 0.35 0.0 0.42 0.40 0.0 0.42 0.35 0.0 0.42 \
    --acceleration-profile ultra_smooth \
    --use-dual-limits \
    --desired-speed-limit 0.025 \
    --actual-speed-limit 0.10
```

## ⚙️ Configuration

### **Default Values in config.py**
```python
# DESIRED limits: Used by trajectory planner (conservative)
DESIRED_MAX_VELOCITY = np.array([0.05, 0.05, 0.05])      # 5 cm/s - very smooth
DESIRED_MAX_ACCELERATION = np.array([0.2, 0.2, 0.2])     # 0.2 m/s² - very smooth

# ACTUAL limits: Used by controller (aggressive)
MAX_VELOCITY = np.array([0.15, 0.15, 0.15])      # 15 cm/s - realistic
MAX_ACCELERATION = np.array([1.0, 1.0, 1.0])     # 1.0 m/s² - aggressive
```

### **Orientation Limits**
```python
# DESIRED limits: Used by trajectory planner (conservative)
DESIRED_MAX_ANGULAR_VELOCITY = np.array([0.2, 0.2, 0.2])      # ≈11.5°/s
DESIRED_MAX_ANGULAR_ACCELERATION = np.array([0.5, 0.5, 0.5])  # 0.5 rad/s²

# ACTUAL limits: Used by controller (aggressive)
MAX_ANGULAR_VELOCITY = np.array([0.5, 0.5, 0.5])      # ≈28.6°/s
MAX_ANGULAR_ACCELERATION = np.array([2.0, 2.0, 2.0])  # 2.0 rad/s²
```

## 🎯 Recommended Configurations

### **Ultra-Smooth Movement**
```bash
python main.py --trajectory realistic \
    --acceleration-profile ultra_smooth \
    --use-dual-limits \
    --desired-speed-limit 0.02 \
    --actual-speed-limit 0.08 \
    --num-points 500 \
    --smooth-commands \
    --filter-alpha 0.02 \
    --max-accel-change 0.005
```

### **Production Movement**
```bash
python main.py --trajectory realistic \
    --acceleration-profile ultra_smooth \
    --use-dual-limits \
    --desired-speed-limit 0.03 \
    --actual-speed-limit 0.10 \
    --num-points 300 \
    --smooth-commands \
    --filter-alpha 0.05 \
    --max-accel-change 0.01
```

### **Fast Movement with Smooth Planning**
```bash
python main.py --trajectory realistic \
    --acceleration-profile ultra_smooth \
    --use-dual-limits \
    --desired-speed-limit 0.04 \
    --actual-speed-limit 0.15 \
    --num-points 200 \
    --smooth-commands \
    --filter-alpha 0.1 \
    --max-accel-change 0.02
```

## 🔧 Testing

Run the test suite to see dual limits in action:

```bash
python test_dual_limits.py
```

This will run various configurations and show you the output.

## 💡 Benefits

1. **Smoother Trajectories**: Lower desired limits ensure very smooth path planning
2. **Better Performance**: Higher actual limits allow more aggressive execution
3. **Flexible Control**: Adjust planning vs. execution independently
4. **Safety**: Conservative planning with aggressive execution
5. **Quality**: Maintains smoothness while improving efficiency

## 🎛️ Parameter Tuning

### **For Maximum Smoothness**
- Set `--desired-speed-limit` very low (0.02-0.03 m/s)
- Set `--actual-speed-limit` 3-6x higher (0.06-0.18 m/s)
- Use `--filter-alpha 0.02` for aggressive smoothing
- Use `--max-accel-change 0.005` for minimal acceleration changes

### **For Balanced Performance**
- Set `--desired-speed-limit` moderate (0.03-0.05 m/s)
- Set `--actual-speed-limit` 2-4x higher (0.06-0.20 m/s)
- Use `--filter-alpha 0.05` for moderate smoothing
- Use `--max-accel-change 0.01` for balanced acceleration control

### **For Fast Movement**
- Set `--desired-speed-limit` higher (0.05-0.08 m/s)
- Set `--actual-speed-limit` 1.5-3x higher (0.075-0.24 m/s)
- Use `--filter-alpha 0.1` for light smoothing
- Use `--max-accel-change 0.02` for faster acceleration changes

## 🚨 Safety Notes

- **Desired limits** should always be lower than **actual limits**
- **Actual limits** should respect your robot's physical capabilities
- Start with conservative values and gradually increase
- Monitor robot behavior during execution
- Use `--mock` flag for testing before real execution

## 🔍 Example Output

When you run with dual limits, you'll see:

```
🎯 DUAL LIMITS MODE ENABLED:
   📐 Planning: 0.020 m/s (conservative)
   🚀 Execution: 0.080 m/s (aggressive)
   📈 Speed ratio: 4.0x

📐 Trajectory planning with DESIRED limits:
   Desired speed limit: 0.020 m/s
   Desired acceleration limit: 0.200 m/s²
   Target duration: 25.0s
   Final duration: 25.0s
```

This shows the system is using conservative limits for planning but can execute more aggressively!
