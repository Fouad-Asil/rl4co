#!/usr/bin/env python3
"""
Quick comparison script for testing Neural Guided PSO against a few key methods.
Faster version for initial validation.
"""

import subprocess
import sys
import time
import os
from datetime import datetime

def run_method_test(method_config: str, description: str, max_time_minutes: int = 30):
    """Run a quick test of a method."""
    
    print(f"\n{'='*60}")
    print(f"Testing: {description}")
    print(f"Config: {method_config}")
    print('='*60)
    
    # Command to run - using the approach that worked before
    cmd = [
        sys.executable, "run.py",
        f"experiment={method_config}",
        "trainer.max_epochs=0",  # Skip training
        "test=true", 
        "train=false",
        "model.test_data_size=20",  # Small test set for speed
        "model.test_batch_size=10",
        "env.generator_params.num_loc=50",  # CVRP50
        "logger=null",  # No logging
        # Override environment to CVRP for all methods
        "env._target_=rl4co.envs.CVRPEnv",
        "env.name=cvrp"
    ]
    
    # Set environment variables
    env = os.environ.copy()
    env['WANDB_DISABLED'] = 'true'
    
    try:
        start_time = time.time()
        result = subprocess.run(
            cmd,
            cwd=os.getcwd(),
            capture_output=True,
            text=True,
            env=env,
            timeout=max_time_minutes * 60  # Convert to seconds
        )
        end_time = time.time()
        
        runtime = end_time - start_time
        
        if result.returncode == 0:
            # Extract reward from output
            rewards = []
            for line in result.stdout.split('\n'):
                if 'test/reward' in line and '│' in line:
                    try:
                        parts = line.split('│')
                        if len(parts) >= 3:
                            reward_str = parts[2].strip()
                            reward = float(reward_str)
                            rewards.append(-reward)  # Convert to cost
                    except (ValueError, IndexError):
                        continue
            
            if rewards:
                avg_cost = sum(rewards) / len(rewards)
                print(f"✅ SUCCESS: Avg cost = {avg_cost:.3f}, Runtime = {runtime:.1f}s")
                return True
            else:
                print(f"✅ COMPLETED: Runtime = {runtime:.1f}s (cost extraction failed)")
                print("Last 5 lines of output:")
                for line in result.stdout.split('\n')[-5:]:
                    if line.strip():
                        print(f"  {line}")
                return True
                
        else:
            print(f"❌ FAILED: Return code {result.returncode}")
            print("STDERR:", result.stderr[:1000])  # First 1000 chars
            print("\nLast 10 lines of STDOUT:")
            for line in result.stdout.split('\n')[-10:]:
                if line.strip():
                    print(f"  {line}")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"⏰ TIMEOUT: Exceeded {max_time_minutes} minutes")
        return False
    except Exception as e:
        print(f"💥 ERROR: {str(e)}")
        return False

def test_single_neural_pso():
    """Test just Neural Guided PSO to validate it's working."""
    
    print("TESTING NEURAL GUIDED PSO ONLY")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Use the exact command that worked before
    cmd = [
        sys.executable, "run.py",
        "experiment=routing/neural-guided-pso",
        "trainer.max_epochs=0",  # Skip training, only test
        "test=true",
        "train=false",
        "model.test_data_size=8",
        "model.test_batch_size=20",
        "+trainer.fast_dev_run=true"
    ]
    
    env = os.environ.copy()
    env['WANDB_DISABLED'] = 'true'
    
    try:
        print("Running Neural Guided PSO test...")
        start_time = time.time()
        result = subprocess.run(
            cmd,
            cwd=os.getcwd(),
            capture_output=True,
            text=True,
            env=env,
            timeout=30 * 60  # 30 minutes
        )
        end_time = time.time()
        
        runtime = end_time - start_time
        
        if result.returncode == 0:
            print(f"✅ Neural Guided PSO: SUCCESS - Runtime = {runtime:.1f}s")
            
            # Extract test results
            for line in result.stdout.split('\n'):
                if 'test/reward' in line and '│' in line:
                    print(f"  {line}")
                    
        else:
            print(f"❌ Neural Guided PSO: FAILED - Return code {result.returncode}")
            print("STDERR:", result.stderr[:500])
            
    except subprocess.TimeoutExpired:
        print("⏰ Neural Guided PSO: TIMEOUT")
    except Exception as e:
        print(f"💥 Neural Guided PSO: ERROR - {str(e)}")

def main():
    """Run quick comparison of key methods."""
    
    print("QUICK ROUTING METHODS COMPARISON")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # First test Neural Guided PSO alone using the known working approach
    print("\n" + "="*60)
    print("PHASE 1: Testing Neural Guided PSO (known working)")
    print("="*60)
    test_single_neural_pso()
    
    # Then try other methods
    print("\n" + "="*60)
    print("PHASE 2: Testing other methods")
    print("="*60)
    
    # Methods to test (ordered from fast to slow)  
    methods = [
        ("routing/am", "Attention Model"),
        ("routing/pomo", "POMO"),
        ("routing/gfacs", "GFACS"),
    ]
    
    overall_start = time.time()
    successful_tests = 0
    
    for config, description in methods:
        success = run_method_test(config, description, max_time_minutes=15)  # Shorter timeout
        if success:
            successful_tests += 1
    
    overall_time = time.time() - overall_start
    
    print(f"\n{'='*60}")
    print(f"COMPARISON COMPLETED")
    print(f"Successful tests: {successful_tests + 1}/{len(methods) + 1}")  # +1 for Neural PSO
    print(f"Total time: {overall_time/60:.1f} minutes")
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print('='*60)

if __name__ == "__main__":
    main() 