#!/usr/bin/env python3
"""
Comprehensive comparison script for routing methods in RL4CO.
Compares Neural Guided PSO against other state-of-the-art methods.
"""

import os
import sys
import time
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from datetime import datetime
import subprocess
import yaml
import logging
from typing import Dict, List, Optional, Tuple

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(f'comparison_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    ]
)

logger = logging.getLogger(__name__)

class MethodComparator:
    """Compare different routing methods on CVRP instances."""
    
    def __init__(self, output_dir: str = "comparison_results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Methods to compare with their experiment configs
        self.methods = {
            'neural-guided-pso': {
                'config': 'routing/neural-guided-pso',
                'description': 'Neural Guided Particle Swarm Optimization'
            },
            'am': {
                'config': 'routing/am',
                'description': 'Attention Model'
            },
            'pomo': {
                'config': 'routing/pomo', 
                'description': 'Policy Optimization with Multiple Optima'
            },
            'deepaco': {
                'config': 'routing/deepaco',
                'description': 'Deep Ant Colony Optimization'
            },
            'gfacs': {
                'config': 'routing/gfacs',
                'description': 'Graph Fuzzy Attention-based Constructive Solver'
            },
            'polynet': {
                'config': 'routing/polynet',
                'description': 'PolyNet'
            },
            'symnco': {
                'config': 'routing/symnco', 
                'description': 'Symmetric Neural Combinatorial Optimization'
            }
        }
        
        # Test configurations
        self.test_configs = [
            {'num_loc': 50, 'test_data_size': 100, 'description': 'CVRP50'},
            {'num_loc': 100, 'test_data_size': 100, 'description': 'CVRP100'},
        ]
        
        self.results = []
        

        
    def run_method_evaluation(self, method: str, test_config: Dict) -> Optional[Dict]:
        """Run evaluation for a single method and test configuration."""
        
        logger.info(f"Testing {method} on {test_config['description']}")
        
        try:
            # Prepare command using the exact format that worked before
            cmd = [
                sys.executable, "run.py",
                f"experiment={self.methods[method]['config']}",
                "trainer.max_epochs=0",  # Skip training, only test
                "test=true",
                "train=false",
                f"model.test_data_size={test_config['test_data_size']}",
                "model.test_batch_size=20",
                f"env.generator_params.num_loc={test_config['num_loc']}",
                "seed=1234"
            ]
            
            # Special handling for Neural Guided PSO
            if method == 'neural-guided-pso':
                cmd.extend([
                    "model.policy_kwargs.n_particles.test=48",
                    "model.policy_kwargs.n_iterations.test=5"
                ])
            
            # Set environment variables
            env = os.environ.copy()
            env['WANDB_DISABLED'] = 'true'
            env['WANDB_MODE'] = 'offline'  # Disable wandb logging
            
            # Run evaluation
            start_time = time.time()
            result = subprocess.run(
                cmd,
                cwd=os.getcwd(),
                capture_output=True,
                text=True,
                env=env,
                timeout=3600*6  # 6 hours timeout
            )
            end_time = time.time()
            
            if result.returncode != 0:
                logger.error(f"Method {method} failed with return code {result.returncode}")
                logger.error(f"STDERR: {result.stderr}")
                return None
                
            # Parse results from output
            return self.parse_results(
                method, test_config, result.stdout, result.stderr, end_time - start_time
            )
            
        except subprocess.TimeoutExpired:
            logger.error(f"Method {method} timed out after 6 hours")
            return None
        except Exception as e:
            logger.error(f"Error running method {method}: {str(e)}")
            return None
            
    def parse_results(self, method: str, test_config: Dict, stdout: str, stderr: str, runtime: float) -> Dict:
        """Parse results from command output."""
        
        # Extract test metrics from output
        rewards = []
        
        # Look for test reward patterns
        for line in stdout.split('\n'):
            if 'test/reward' in line and '│' in line:
                # Extract reward value from table format
                try:
                    parts = line.split('│')
                    if len(parts) >= 3:
                        reward_str = parts[2].strip()
                        reward = float(reward_str)
                        rewards.append(-reward)  # Convert to cost (positive)
                except (ValueError, IndexError):
                    continue
        
        # If no table format found, try other patterns
        if not rewards:
            import re
            reward_pattern = r'test/reward.*?(-?\d+\.?\d*)'
            matches = re.findall(reward_pattern, stdout)
            rewards = [-float(match) for match in matches]  # Convert to cost
        
        # Calculate statistics
        if rewards:
            avg_cost = np.mean(rewards)
            std_cost = np.std(rewards)
            min_cost = np.min(rewards)
            max_cost = np.max(rewards)
        else:
            # Fallback: try to extract any numerical values that look like costs
            import re
            number_pattern = r'-?\d+\.?\d+'
            numbers = [float(m) for m in re.findall(number_pattern, stdout) if 15 <= float(m) <= 50]
            if numbers:
                avg_cost = np.mean(numbers)
                std_cost = np.std(numbers) if len(numbers) > 1 else 0
                min_cost = np.min(numbers)
                max_cost = np.max(numbers)
            else:
                logger.warning(f"Could not parse results for {method}")
                avg_cost = std_cost = min_cost = max_cost = None
        
        return {
            'method': method,
            'description': self.methods[method]['description'],
            'problem': test_config['description'],
            'num_locations': test_config['num_loc'],
            'test_instances': test_config['test_data_size'],
            'avg_cost': avg_cost,
            'std_cost': std_cost,
            'min_cost': min_cost,
            'max_cost': max_cost,
            'runtime_seconds': runtime,
            'runtime_per_instance': runtime / test_config['test_data_size'] if runtime > 0 else None,
            'success': avg_cost is not None
        }
        
    def run_comparison(self, methods: Optional[List[str]] = None, test_configs: Optional[List[Dict]] = None):
        """Run full comparison across methods and test configurations."""
        
        methods_to_test = methods or list(self.methods.keys())
        configs_to_test = test_configs or self.test_configs
        
        logger.info(f"Starting comparison of {len(methods_to_test)} methods on {len(configs_to_test)} configurations")
        
        total_tests = len(methods_to_test) * len(configs_to_test)
        completed_tests = 0
        
        for method in methods_to_test:
            for test_config in configs_to_test:
                completed_tests += 1
                logger.info(f"Progress: {completed_tests}/{total_tests} - Testing {method} on {test_config['description']}")
                
                result = self.run_method_evaluation(method, test_config)
                if result:
                    self.results.append(result)
                    logger.info(f"✓ {method}: avg_cost={result['avg_cost']:.3f}, runtime={result['runtime_seconds']:.1f}s")
                else:
                    logger.error(f"✗ {method}: Failed")
                    # Still record the failure
                    self.results.append({
                        'method': method,
                        'description': self.methods[method]['description'],
                        'problem': test_config['description'],
                        'num_locations': test_config['num_loc'],
                        'test_instances': test_config['test_data_size'],
                        'avg_cost': None,
                        'std_cost': None,
                        'min_cost': None,
                        'max_cost': None,
                        'runtime_seconds': None,
                        'runtime_per_instance': None,
                        'success': False
                    })
        
        self.save_results()
        self.generate_summary()
        
    def save_results(self):
        """Save detailed results to CSV."""
        
        if not self.results:
            logger.warning("No results to save")
            return
            
        df = pd.DataFrame(self.results)
        csv_path = self.output_dir / f"detailed_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        df.to_csv(csv_path, index=False)
        logger.info(f"Detailed results saved to {csv_path}")
        
    def generate_summary(self):
        """Generate and display summary statistics."""
        
        if not self.results:
            logger.warning("No results to summarize")
            return
            
        df = pd.DataFrame(self.results)
        successful_results = df[df['success'] == True]
        
        if successful_results.empty:
            logger.error("No successful results to summarize")
            return
        
        print("\n" + "="*80)
        print("ROUTING METHODS COMPARISON SUMMARY")
        print("="*80)
        
        # Summary by problem size
        for problem in successful_results['problem'].unique():
            problem_results = successful_results[successful_results['problem'] == problem]
            
            print(f"\n{problem} Results:")
            print("-" * 50)
            
            summary_table = []
            for method in problem_results['method'].unique():
                method_data = problem_results[problem_results['method'] == method].iloc[0]
                summary_table.append({
                    'Method': method,
                    'Avg Cost': f"{method_data['avg_cost']:.3f}" if method_data['avg_cost'] else "Failed",
                    'Std Dev': f"{method_data['std_cost']:.3f}" if method_data['std_cost'] else "N/A",
                    'Min Cost': f"{method_data['min_cost']:.3f}" if method_data['min_cost'] else "N/A",
                    'Runtime (s)': f"{method_data['runtime_seconds']:.1f}" if method_data['runtime_seconds'] else "N/A",
                    'Time/Instance (s)': f"{method_data['runtime_per_instance']:.3f}" if method_data['runtime_per_instance'] else "N/A"
                })
            
            summary_df = pd.DataFrame(summary_table)
            print(summary_df.to_string(index=False))
        
        # Overall best performers
        print(f"\n🏆 BEST PERFORMERS:")
        print("-" * 30)
        
        for problem in successful_results['problem'].unique():
            problem_results = successful_results[successful_results['problem'] == problem]
            if not problem_results.empty:
                best_method = problem_results.loc[problem_results['avg_cost'].idxmin()]
                print(f"{problem}: {best_method['method']} (avg cost: {best_method['avg_cost']:.3f})")
        
        # Runtime analysis
        print(f"\n⚡ FASTEST METHODS:")
        print("-" * 25)
        
        for problem in successful_results['problem'].unique():
            problem_results = successful_results[successful_results['problem'] == problem]
            if not problem_results.empty and not problem_results['runtime_seconds'].isna().all():
                fastest_method = problem_results.loc[problem_results['runtime_seconds'].idxmin()]
                print(f"{problem}: {fastest_method['method']} ({fastest_method['runtime_seconds']:.1f}s)")
        
        # Save summary
        summary_path = self.output_dir / f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(summary_path, 'w') as f:
            f.write("ROUTING METHODS COMPARISON SUMMARY\n")
            f.write("="*50 + "\n\n")
            f.write(summary_df.to_string(index=False))
        
        print(f"\nSummary saved to {summary_path}")
        print("="*80)


def main():
    """Main comparison function."""
    
    # Parse command line arguments
    import argparse
    parser = argparse.ArgumentParser(description="Compare routing methods in RL4CO")
    parser.add_argument("--methods", nargs="+", 
                       help="Methods to compare (default: all available)")
    parser.add_argument("--problem-sizes", nargs="+", type=int, default=[50],
                       help="Problem sizes to test")
    parser.add_argument("--test-instances", type=int, default=100,
                       help="Number of test instances per configuration")
    parser.add_argument("--output-dir", default="comparison_results",
                       help="Output directory for results")
    
    args = parser.parse_args()
    
    # Create comparator
    comparator = MethodComparator(output_dir=args.output_dir)
    
    # Configure test configs if specified
    if args.problem_sizes != [50] or args.test_instances != 100:
        test_configs = []
        for size in args.problem_sizes:
            test_configs.append({
                'num_loc': size,
                'test_data_size': args.test_instances,
                'description': f'CVRP{size}'
            })
        comparator.test_configs = test_configs
    
    # Run comparison
    comparator.run_comparison(methods=args.methods)


if __name__ == "__main__":
    main() 