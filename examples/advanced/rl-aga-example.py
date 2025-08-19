#!/usr/bin/env python3

"""
Example script for training and evaluating the RL-AGA model on TSP.
This demonstrates how to use the Reinforcement Learning-Guided Adaptive Genetic Algorithm.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader

from rl4co.envs import get_env
from rl4co.envs.routing.tsp.generator import TSPGenerator
from rl4co.models.zoo.rl_aga import RLAGA
from rl4co.utils.trainer import RL4COTrainer


def main():
    # Set random seed for reproducibility
    torch.manual_seed(1234)
    
    # Create TSP generator with 20 nodes
    generator = TSPGenerator(num_loc=20)
    
    # Create TSP environment with the generator
    env = get_env("tsp", generator=generator)
    
    # Create RL-AGA model
    model = RLAGA(
        env=env,
        population_size=50,  # Smaller population for faster training
        num_generations=30,  # Fewer generations for faster training
        crossover_operators=["order1", "pmx", "edge"],
        mutation_operators=["swap", "2opt", "scramble"],
        crossover_rates=[0.5, 0.7, 0.9],
        mutation_rates=[0.05, 0.1, 0.2],
        selection_methods=["tournament", "roulette", "rank"],
        diversity_weight=0.1,
        hidden_dim=64,
        clip_range=0.2,
        ppo_epochs=4,
        mini_batch_size=32,
        vf_lambda=0.5,
        entropy_lambda=0.01,
        optimizer_kwargs={"lr": 0.0005},
    )
    
    # Create trainer
    trainer = RL4COTrainer(
        max_epochs=10,  # Train for 10 epochs
        gradient_clip_val=1.0,
    )
    
    # Generate training and validation data
    train_data = env.generator(batch_size=[1000])
    val_data = env.generator(batch_size=[100])
    
    # Create data loaders
    train_dataloader = DataLoader(
        env.dataset_cls(train_data),
        batch_size=16,
        shuffle=True,
    )
    val_dataloader = DataLoader(
        env.dataset_cls(val_data),
        batch_size=16,
    )
    
    # Train the model
    print("Training RL-AGA model...")
    trainer.fit(model, train_dataloader, val_dataloader)
    
    # Evaluate the model
    print("Evaluating RL-AGA model...")
    results = trainer.test(model, val_dataloader)
    
    print(f"Test results: {results}")
    
    # Visualize the learning curve
    train_rewards = trainer.callback_metrics.get("train/reward", [])
    val_rewards = trainer.callback_metrics.get("val/reward", [])
    
    plt.figure(figsize=(10, 6))
    plt.plot(train_rewards, label="Train Reward")
    plt.plot(val_rewards, label="Validation Reward")
    plt.xlabel("Epoch")
    plt.ylabel("Reward")
    plt.title("RL-AGA Learning Curve")
    plt.legend()
    plt.savefig("rl_aga_learning_curve.png")
    plt.close()
    
    # Demonstrate using the trained model on a single instance
    test_instance = env.generator(batch_size=[1])
    
    # Run the model on the test instance
    print("Running RL-AGA on a test instance...")
    with torch.no_grad():
        # Reset GA controller environment
        td = model.env.reset(test_instance)
        
        # Track metrics
        generation_rewards = []
        best_fitnesses = []
        diversity_values = []
        
        # Run episode
        done = False
        while not done:
            # Get observation
            obs = td.get("observation")
            
            # Sample action from policy
            action_dict = model.policy.sample_action(obs)
            actions = action_dict['actions']
            
            # Print action choices
            print(f"Generation {model.env.generation + 1}:")
            print(f"  Crossover: {model.env.crossover_operators[actions['crossover_op'].item()]}")
            print(f"  Mutation: {model.env.mutation_operators[actions['mutation_op'].item()]}")
            print(f"  Crossover rate: {model.env.crossover_rates[actions['crossover_rate'].item()]}")
            print(f"  Mutation rate: {model.env.mutation_rates[actions['mutation_rate'].item()]}")
            print(f"  Selection: {model.env.selection_methods[actions['selection_method'].item()]}")
            
            # Create action TensorDict
            action_td = {
                "action": {
                    "crossover_op": actions['crossover_op'][0],
                    "mutation_op": actions['mutation_op'][0],
                    "crossover_rate": actions['crossover_rate'][0],
                    "mutation_rate": actions['mutation_rate'][0],
                    "selection_method": actions['selection_method'][0],
                },
            }
            
            # Step environment
            step_td = model.env.step(action_td)
            next_td = step_td.get("next")
            reward = next_td.get("reward").item()
            done = next_td.get("done").item()
            
            # Get metrics
            best_fitness = model.env.best_fitness.item()
            diversity = model.env._calculate_diversity(model.env.population).item()
            
            # Store metrics
            generation_rewards.append(reward)
            best_fitnesses.append(best_fitness)
            diversity_values.append(diversity)
            
            print(f"  Reward: {reward:.4f}")
            print(f"  Best fitness: {best_fitness:.4f}")
            print(f"  Diversity: {diversity:.4f}")
            print()
    
    # Visualize metrics
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(generation_rewards)
    plt.xlabel("Generation")
    plt.ylabel("Reward")
    plt.title("Rewards per Generation")
    
    plt.subplot(1, 3, 2)
    plt.plot(best_fitnesses)
    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")
    plt.title("Best Fitness per Generation")
    
    plt.subplot(1, 3, 3)
    plt.plot(diversity_values)
    plt.xlabel("Generation")
    plt.ylabel("Diversity")
    plt.title("Population Diversity per Generation")
    
    plt.tight_layout()
    plt.savefig("rl_aga_metrics.png")
    plt.close()
    
    # Print final solution
    best_solution = model.env.best_individual
    print(f"Final best solution: {best_solution}")
    
    # Calculate actual tour length
    tour_length = -env.get_reward(test_instance, best_solution.unsqueeze(0)).item()
    print(f"Tour length: {tour_length:.4f}")
    
    # Visualize the solution if it's a TSP instance
    if hasattr(env, "render") and "loc" in test_instance:
        # Get coordinates
        coords = test_instance["loc"].squeeze(0)
        
        # Plot the tour
        plt.figure(figsize=(8, 8))
        
        # Plot cities
        plt.scatter(coords[:, 0], coords[:, 1], c='blue', s=50)
        
        # Plot tour
        tour_coords = coords[best_solution]
        plt.plot(tour_coords[:, 0], tour_coords[:, 1], 'r-', alpha=0.7)
        
        # Connect back to the start
        plt.plot([tour_coords[-1, 0], tour_coords[0, 0]], 
                [tour_coords[-1, 1], tour_coords[0, 1]], 'r-', alpha=0.7)
        
        # Add city labels
        for i, (x, y) in enumerate(coords):
            plt.text(x, y, str(i), fontsize=12)
        
        plt.title(f"TSP Tour (Length: {tour_length:.4f})")
        plt.savefig("rl_aga_tsp_solution.png")
        plt.close()


if __name__ == "__main__":
    main() 