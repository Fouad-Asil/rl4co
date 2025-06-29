# Routing Methods Comparison Scripts

This directory contains scripts to compare the Neural Guided PSO implementation against other state-of-the-art routing methods in RL4CO.

## Scripts Overview

### 1. `quick_compare.py` - Quick Validation
**Purpose**: Fast comparison for initial validation  
**Runtime**: ~30-60 minutes  
**Test Size**: 20 instances per method

```bash
# Run quick comparison
python quick_compare.py
```

**Features**:
- Tests 4 key methods: Neural Guided PSO, Attention Model, POMO, GFACS
- Uses CVRP50 instances
- 30-minute timeout per method
- Real-time progress display

### 2. `compare_methods.py` - Comprehensive Analysis
**Purpose**: Detailed benchmarking with statistical analysis  
**Runtime**: 2-6 hours (depending on configuration)  
**Test Size**: Configurable (default: 100 instances)

```bash
# Run full comparison with default settings
python compare_methods.py

# Compare specific methods
python compare_methods.py --methods neural-guided-pso am pomo

# Test different problem sizes
python compare_methods.py --problem-sizes 50 100 --test-instances 50

# Custom output directory
python compare_methods.py --output-dir my_results
```

## Available Methods

| Method | Config | Description |
|--------|--------|-------------|
| `neural-guided-pso` | `routing/neural-guided-pso` | Neural Guided Particle Swarm Optimization |
| `am` | `routing/am` | Attention Model |
| `pomo` | `routing/pomo` | Policy Optimization with Multiple Optima |
| `deepaco` | `routing/deepaco` | Deep Ant Colony Optimization |
| `gfacs` | `routing/gfacs` | Graph Fuzzy Attention-based Constructive Solver |
| `polynet` | `routing/polynet` | PolyNet |
| `symnco` | `routing/symnco` | Symmetric Neural Combinatorial Optimization |

## Output Files

### Quick Compare
- Console output with real-time results
- Shows success/failure status and basic metrics

### Comprehensive Analysis
- `detailed_results_YYYYMMDD_HHMMSS.csv`: Raw data for all tests
- `summary_YYYYMMDD_HHMMSS.txt`: Statistical summary
- `comparison_YYYYMMDD_HHMMSS.log`: Detailed execution log

## Sample Output

```
ROUTING METHODS COMPARISON SUMMARY
================================================================================

CVRP50 Results:
--------------------------------------------------
                Method  Avg Cost  Std Dev  Min Cost  Runtime (s)  Time/Instance (s)
        neural-guided-pso    24.865    1.234    23.456        120.5          1.205
                       am    25.123    0.987    24.001         45.2          0.452
                     pomo    24.756    1.156    23.234         67.8          0.678
                    gfacs    25.456    1.345    24.123         89.1          0.891

🏆 BEST PERFORMERS:
------------------------------
CVRP50: pomo (avg cost: 24.756)

⚡ FASTEST METHODS:
-------------------------
CVRP50: am (45.2s)
```

## Usage Tips

### For Quick Testing
```bash
# Test just Neural Guided PSO vs Attention Model
python quick_compare.py
```

### For Research/Benchmarking
```bash
# Comprehensive comparison with statistical significance
python compare_methods.py --test-instances 1000 --problem-sizes 50 100 200
```

### For Development
```bash
# Test new implementation quickly
python compare_methods.py --methods neural-guided-pso --test-instances 10
```

## Requirements

- RL4CO framework installed
- GPU recommended (CPU will work but slower)
- Python packages: `pandas`, `numpy`

## Configuration

### Problem Sizes
- **CVRP50**: Standard benchmark (50 customers)
- **CVRP100**: Medium scale (100 customers)  
- **CVRP200**: Large scale (200 customers)

### Test Instances
- **Quick validation**: 10-20 instances
- **Development**: 50-100 instances
- **Research**: 1000+ instances

### Timeouts
- Quick compare: 30 minutes per method
- Comprehensive: 1 hour per method
- Adjustable via script parameters

## Troubleshooting

### Common Issues

1. **Method fails to load**
   ```
   Error: Could not load experiment config
   ```
   - Check that the method config exists in `configs/experiment/routing/`
   - Verify method is properly implemented

2. **Out of memory**
   ```
   CUDA out of memory
   ```
   - Reduce batch size: `model.test_batch_size=10`
   - Reduce test instances: `--test-instances 20`

3. **Long runtime**
   ```
   Method taking too long
   ```
   - Use quick_compare.py for faster results
   - Reduce problem size or test instances

### Performance Notes

- Neural Guided PSO is typically slower than constructive methods (AM, POMO)
- PSO methods excel in solution quality but require more computation time
- GPU acceleration significantly improves performance

## Extending the Scripts

### Adding New Methods
1. Add method config to `configs/experiment/routing/`
2. Update `methods` dictionary in comparison script
3. Test with `quick_compare.py` first

### Custom Metrics
Modify `parse_results()` function to extract additional metrics:
- Solution diversity
- Convergence rate
- Memory usage

### Different Problems
Change environment in config template:
```yaml
env:
  _target_: rl4co.envs.TSPEnv  # For TSP instead of CVRP
```

## Example Workflows

### 1. Method Development
```bash
# Quick validation during development
python quick_compare.py

# Detailed analysis when ready
python compare_methods.py --methods neural-guided-pso am --test-instances 100
```

### 2. Research Paper
```bash
# Comprehensive benchmark
python compare_methods.py --problem-sizes 50 100 200 --test-instances 1000
```

### 3. Conference Demo
```bash
# Fast demonstration
python quick_compare.py > demo_results.txt
```

## Contact & Support

For issues with the comparison scripts:
1. Check the generated log files
2. Verify RL4CO installation
3. Test individual methods separately

For Neural Guided PSO specific issues:
- Check particle system implementation
- Verify capacity repair function
- Monitor memory usage during PSO iterations 