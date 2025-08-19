# RL-AGA: Reinforcement Learning-Guided Adaptive Genetic Algorithm

This module implements the Reinforcement Learning-Guided Adaptive Genetic Algorithm (RL-AGA), a novel approach that combines reinforcement learning with genetic algorithms to solve combinatorial optimization problems.

## Overview

RL-AGA uses a reinforcement learning policy to adaptively control the parameters and operators of a genetic algorithm. The key insight is to formulate the GA control as a sequential decision-making problem, where the RL agent decides at each generation:

1. Which crossover operator to use
2. Which mutation operator to use
3. What crossover rate to apply
4. What mutation rate to apply
5. Which selection method to use

This approach allows the GA to adapt its search strategy based on the current state of the population and the optimization progress.

## Architecture

The implementation consists of two main components:

1. **GA Controller Environment (`GAControllerEnv`)**: A gym-style environment that wraps any RL4CO environment and provides an interface for controlling a genetic algorithm. The environment handles:
   - Population initialization
   - Genetic operators (crossover, mutation, selection)
   - Fitness evaluation
   - Diversity calculation
   - Reward computation

2. **RL-AGA Model (`RLAGA`)**: A PPO-based model that learns to control the GA parameters. It includes:
   - A policy network with multiple action heads for different GA parameters
   - A critic network for value estimation
   - PPO training logic

## Features

- **Domain-agnostic**: Works with any RL4CO environment (TSP, CVRP, JSSP, etc.)
- **Flexible operator selection**: Supports multiple crossover and mutation operators
- **Adaptive parameter control**: Learns to adjust crossover and mutation rates
- **Diversity-aware**: Considers population diversity in the reward function
- **GPU-accelerated**: Leverages PyTorch for efficient computation

## Usage

### Basic Example

```python
from rl4co.envs import get_env
from rl4co.models.zoo.rl_aga import RLAGA

# Create environment
env = get_env("tsp", num_loc=20)

# Create RL-AGA model
model = RLAGA(
    env=env,
    population_size=50,
    num_generations=30,
    crossover_operators=["order1", "pmx", "edge"],
    mutation_operators=["swap", "2opt", "scramble"],
    crossover_rates=[0.5, 0.7, 0.9],
    mutation_rates=[0.05, 0.1, 0.2],
    selection_methods=["tournament", "roulette", "rank"],
)

# Train the model
trainer = RL4COTrainer(model=model)
trainer.fit(train_dataloader, val_dataloader)
```

### Using Hydra Configuration

```bash
python run.py experiment=routing/rl-aga-tsp
```

## Genetic Operators

### Crossover Operators
- **Order-1 (OX1)**: Preserves relative order of elements
- **Partially Mapped (PMX)**: Preserves absolute positions
- **Edge Recombination (ERX)**: Preserves adjacency information

### Mutation Operators
- **Swap**: Exchanges two random positions
- **2-opt**: Reverses a random subsequence
- **Scramble**: Randomly reorders a subsequence

### Selection Methods
- **Tournament**: Selects the best individual from a random subset
- **Roulette Wheel**: Selection probability proportional to fitness
- **Rank-based**: Selection probability based on fitness rank

## References

- Karafotias, G., Hoogendoorn, M., & Eiben, A. E. (2015). Parameter Control in Evolutionary Algorithms: Trends and Challenges. IEEE Transactions on Evolutionary Computation, 19(2), 167-187.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal Policy Optimization Algorithms. arXiv preprint arXiv:1707.06347.
- Eiben, A. E., Hinterding, R., & Michalewicz, Z. (1999). Parameter Control in Evolutionary Algorithms. IEEE Transactions on Evolutionary Computation, 3(2), 124-141. 