#!/usr/bin/env python3
"""
Simple demo comparing Neural Guided PSO with Attention Model.
This is a minimal example for demonstration purposes.
"""

import subprocess
import sys
import time
import os

def run_single_test(experiment_config: str, method_name: str):
    """Run a single method test."""
    
    print(f"\n📊 Testing {method_name}")
    print("-" * 50)
    
    cmd = [
        sys.executable, "run.py",
        f"experiment={experiment_config}",
        "trainer.max_epochs=0",  # Skip training
        "test=true",
        "train=false", 
        "model.test_data_size=10",  # Very small for demo
        "model.test_batch_size=5",
        "+trainer.fast_dev_run=true"
    ]
    
    env = os.environ.copy()
    env['WANDB_DISABLED'] = 'true'
    
    try:
        start_time = time.time()
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            timeout=600  # 10 minutes max
        )
        runtime = time.time() - start_time
        
        if result.returncode == 0:
            print(f"✅ {method_name}: SUCCESS ({runtime:.1f}s)")
            
            # Extract and display results
            for line in result.stdout.split('\n'):
                if 'test/reward' in line and '│' in line:
                    print(f"   Result: {line}")
            return True
        else:
            print(f"❌ {method_name}: FAILED")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"⏰ {method_name}: TIMEOUT")
        return False
    except Exception as e:
        print(f"💥 {method_name}: ERROR - {str(e)}")
        return False

def main():
    """Run simple demo comparison."""
    
    print("🚀 NEURAL GUIDED PSO DEMO COMPARISON")
    print("=" * 60)
    print("Comparing Neural Guided PSO vs Attention Model")
    print("Small test set for quick demonstration")
    print("=" * 60)
    
    start_time = time.time()
    
    # Test methods
    methods = [
        ("routing/neural-guided-pso", "Neural Guided PSO"),
        ("routing/am", "Attention Model"),
    ]
    
    results = {}
    for config, name in methods:
        results[name] = run_single_test(config, name)
    
    # Summary
    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print("DEMO RESULTS SUMMARY")
    print(f"{'='*60}")
    
    for method, success in results.items():
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"{method:20}: {status}")
    
    print(f"\nTotal demo time: {total_time:.1f} seconds")
    print("\n💡 For comprehensive comparison, use:")
    print("   python compare_methods.py")
    print("   python quick_compare.py")

if __name__ == "__main__":
    main() 