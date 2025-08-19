#!/usr/bin/env python3

"""
Test script for the RL-AGA implementation.
This script performs basic functionality tests on the RL-AGA components.
"""

import torch
import unittest
from tensordict.tensordict import TensorDict

from rl4co.envs import get_env
from rl4co.envs.ga.controller import GAControllerEnv
from rl4co.models.zoo.rl_aga import RLAGA
from rl4co.models.zoo.rl_aga.model import RLAGAPolicy, RLAGACritic


class TestRLAGA(unittest.TestCase):
    """Test cases for the RL-AGA implementation."""
    
    def setUp(self):
        """Set up test environment."""
        # Set random seed for reproducibility
        torch.manual_seed(42)
        
        # Create TSP environment with 10 nodes
        self.env = get_env("tsp")
        
        # Create GA controller environment
        self.ga_env = GAControllerEnv(
            env=self.env,
            population_size=10,
            num_generations=5,
            crossover_operators=["order1", "pmx"],
            mutation_operators=["swap", "2opt"],
            crossover_rates=[0.5, 0.7],
            mutation_rates=[0.1, 0.2],
            selection_methods=["tournament", "roulette"],
        )
        
        # Create RL-AGA model
        self.model = RLAGA(
            env=self.env,
            population_size=10,
            num_generations=5,
            crossover_operators=["order1", "pmx"],
            mutation_operators=["swap", "2opt"],
            crossover_rates=[0.5, 0.7],
            mutation_rates=[0.1, 0.2],
            selection_methods=["tournament", "roulette"],
            hidden_dim=32,
        )
    
    def test_ga_env_reset(self):
        """Test GA environment reset."""
        # Generate a problem instance with 10 nodes
        td = self.env.generator(batch_size=[1])
        
        # Reset environment
        reset_td = self.ga_env.reset(td)
        
        # Check that reset returns a TensorDict
        self.assertIsInstance(reset_td, TensorDict)
        
        # Check that observation is present
        self.assertIn("observation", reset_td)
        
        # Check observation shape
        obs = reset_td["observation"]
        self.assertEqual(len(obs.shape), 1)  # Should be a 1D tensor
        
        # Check that population is initialized
        self.assertIsNotNone(self.ga_env.population)
        self.assertEqual(self.ga_env.population.shape[0], 10)  # Population size
        
        # Check that best individual is tracked
        self.assertIsNotNone(self.ga_env.best_individual)
        self.assertIsNotNone(self.ga_env.best_fitness)
        
        print("GA environment reset test passed!")
    
    def test_ga_env_step(self):
        """Test GA environment step."""
        # Generate a problem instance with 10 nodes
        td = self.env.generator(batch_size=[1])
        
        # Reset environment
        reset_td = self.ga_env.reset(td)
        
        # Create action
        action_td = TensorDict({
            "action": {
                "crossover_op": torch.tensor(0),
                "mutation_op": torch.tensor(0),
                "crossover_rate": torch.tensor(0),
                "mutation_rate": torch.tensor(0),
                "selection_method": torch.tensor(0),
            },
        }, batch_size=[])
        
        # Step environment
        step_td = self.ga_env.step(action_td)
        
        # Check that step returns a TensorDict
        self.assertIsInstance(step_td, TensorDict)
        
        # Check that observation, reward, and done are present in the next field
        self.assertIn("next", step_td)
        next_td = step_td["next"]
        self.assertIn("observation", next_td)
        self.assertIn("reward", next_td)
        self.assertIn("done", next_td)
        
        # Check that generation is incremented
        self.assertEqual(self.ga_env.generation, 1)
        
        print("GA environment step test passed!")
    
    def test_policy_network(self):
        """Test policy network."""
        # Create policy network
        input_dim = 10
        policy = RLAGAPolicy(
            input_dim=input_dim,
            hidden_dim=32,
            num_crossover_ops=2,
            num_mutation_ops=2,
            num_crossover_rates=2,
            num_mutation_rates=2,
            num_selection_methods=2,
        )
        
        # Create dummy observation
        obs = torch.randn(1, input_dim)
        
        # Forward pass
        output = policy(obs)
        
        # Check output structure
        self.assertIn("crossover_op", output)
        self.assertIn("mutation_op", output)
        self.assertIn("crossover_rate", output)
        self.assertIn("mutation_rate", output)
        self.assertIn("selection_method", output)
        
        # Check that each output has logits and probs
        for key in output:
            self.assertIn("logits", output[key])
            self.assertIn("probs", output[key])
        
        # Check that probabilities sum to 1
        for key in output:
            probs = output[key]["probs"]
            self.assertAlmostEqual(probs.sum().item(), 1.0, places=5)
        
        # Test action sampling
        action_dict = policy.sample_action(obs)
        
        # Check that actions and log_probs are present
        self.assertIn("actions", action_dict)
        self.assertIn("log_probs", action_dict)
        
        print("Policy network test passed!")
    
    def test_critic_network(self):
        """Test critic network."""
        # Create critic network
        input_dim = 10
        critic = RLAGACritic(
            input_dim=input_dim,
            hidden_dim=32,
        )
        
        # Create dummy observation
        obs = torch.randn(1, input_dim)
        
        # Forward pass
        value = critic(obs)
        
        # Check output shape
        self.assertEqual(value.shape, (1, 1))
        
        print("Critic network test passed!")
    
    def test_model_forward(self):
        """Test model forward pass."""
        # Generate a problem instance with 10 nodes
        td = self.env.generator(batch_size=[1])
        
        # Reset environment
        reset_td = self.model.env.reset(td)
        
        # Create a dummy TensorDict with the right structure for the model
        dummy_td = TensorDict({
            "observation": reset_td.get("observation").unsqueeze(0),
        }, batch_size=[1])
        
        # Forward pass
        with torch.no_grad():
            output = self.model(dummy_td, env=self.model.env)
        
        # Check output structure
        self.assertIn("actions", output)
        self.assertIn("log_likelihood", output)
        self.assertIn("reward", output)
        
        print("Model forward pass test passed!")
    
    def test_full_episode(self):
        """Test running a full episode."""
        # Generate a problem instance with 10 nodes
        td = self.env.generator(batch_size=[1])
        
        # Reset environment
        reset_td = self.model.env.reset(td)
        
        # Run episode
        with torch.no_grad():
            obs = reset_td.get("observation")
            done = False
            
            while not done:
                # Sample action from policy
                action_dict = self.model.policy.sample_action(obs)
                actions = action_dict['actions']
                
                # Create action TensorDict
                action_td = TensorDict({
                    "action": {
                        "crossover_op": actions['crossover_op'][0],
                        "mutation_op": actions['mutation_op'][0],
                        "crossover_rate": actions['crossover_rate'][0],
                        "mutation_rate": actions['mutation_rate'][0],
                        "selection_method": actions['selection_method'][0],
                    },
                }, batch_size=[])
                
                # Step environment
                step_td = self.model.env.step(action_td)
                next_td = step_td.get("next")
                next_obs = next_td.get("observation")
                done = next_td.get("done").item()
                
                # Update observation
                obs = next_obs
        
        # Check that all generations were completed
        self.assertEqual(self.model.env.generation, 5)
        
        # Check that best solution is available
        self.assertIsNotNone(self.model.env.best_individual)
        self.assertIsNotNone(self.model.env.best_fitness)
        
        print("Full episode test passed!")


if __name__ == "__main__":
    unittest.main() 