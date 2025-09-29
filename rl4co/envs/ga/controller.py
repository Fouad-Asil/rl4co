import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, List, Optional, Tuple, Union

from tensordict.tensordict import TensorDict
from torchrl.envs import EnvBase

from rl4co.envs.common.base import RL4COEnvBase
from rl4co.utils.pylogger import get_pylogger

log = get_pylogger(__name__)


class GAControllerEnv(EnvBase):
    """Reinforcement Learning-Guided Adaptive Genetic Algorithm (RL-AGA) Environment.
    
    This environment wraps any RL4CO environment and provides a control interface for a 
    genetic algorithm that operates on the underlying environment. The RL agent learns to 
    control the GA's operators and parameters based on the current state of the population.
    
    Args:
        env: The underlying RL4CO environment
        population_size: Size of the GA population
        num_generations: Maximum number of generations per episode
        crossover_operators: List of crossover operator names
        mutation_operators: List of mutation operator names
        crossover_rates: List of possible crossover rates
        mutation_rates: List of possible mutation rates
        selection_methods: List of selection method names
        diversity_weight: Weight for diversity in the reward function
    """
    def __init__(
        self,
        env: RL4COEnvBase,
        population_size: int = 100,
        num_generations: int = 50,
        crossover_operators: List[str] = ["order1", "pmx", "edge"],
        mutation_operators: List[str] = ["swap", "2opt", "scramble"],
        crossover_rates: List[float] = [0.5, 0.6, 0.7, 0.8, 0.9],
        mutation_rates: List[float] = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
        selection_methods: List[str] = ["tournament", "roulette", "rank"],
        diversity_weight: float = 0.1,
        seed: int = None,
        cola_enabled: bool = True,
        cola_delta_f_threshold: float = 0.01,
        cola_diversity_threshold: float = 0.1,
        cola_reinject_period: int = 10,
    ):
        super().__init__()
        self.env = env
        self.population_size = population_size
        self.num_generations = num_generations
        self.crossover_operators = crossover_operators
        self.mutation_operators = mutation_operators
        self.crossover_rates = crossover_rates
        self.mutation_rates = mutation_rates
        self.selection_methods = selection_methods
        self.diversity_weight = diversity_weight
        self.cola_enabled = cola_enabled
        if self.cola_enabled:
            self.cola_controller = COLAController(
                delta_f_threshold=cola_delta_f_threshold,
                diversity_threshold=cola_diversity_threshold,
                reinject_period=cola_reinject_period
            )
        # Set random seed
        if seed is not None:
            self.set_seed(seed)
        # Define action and observation spaces
        self.action_space = spaces.Dict({
            'crossover_op': spaces.Discrete(len(crossover_operators)),
            'mutation_op': spaces.Discrete(len(mutation_operators)),
            'crossover_rate': spaces.Discrete(len(crossover_rates)),
            'mutation_rate': spaces.Discrete(len(mutation_rates)),
            'selection_method': spaces.Discrete(len(selection_methods)),
        })
        # Observation space includes:
        # 1. Best fitness (1)
        # 2. Mean fitness (1)
        # 3. Population diversity (1)
        # 4. Generation index / budget (1)
        # 5. Operator success history (len(crossover_operators) + len(mutation_operators))
        obs_dim = 4 + len(crossover_operators) + len(mutation_operators)
        # Add task-specific features based on environment type
        self.task_specific_dim = self._get_task_specific_dim()
        obs_dim += self.task_specific_dim
        self.observation_space = spaces.Box(
            low=-float('inf'), 
            high=float('inf'), 
            shape=(obs_dim,)
        )
        # Initialize population and other state variables
        self.population = None
        self.population_fitness = None
        self.best_individual = None
        self.best_fitness = None
        self.generation = 0
        self.operator_success = {
            'crossover': torch.zeros(len(crossover_operators)),
            'mutation': torch.zeros(len(mutation_operators)),
        }
        
        # Initialize population and other state variables
        self.population = None
        self.population_fitness = None
        self.best_individual = None
        self.best_fitness = None
        self.generation = 0
        self.operator_success = {
            'crossover': torch.zeros(len(crossover_operators)),
            'mutation': torch.zeros(len(mutation_operators)),
        }
        
    def _get_task_specific_dim(self) -> int:
        env_name = self.env.name
        if 'tsp' in env_name or 'vrp' in env_name or 'pdp' in env_name:
            # For routing problems, we include basic stats about the distance matrix
            return 3  # min, mean, max distances
        elif 'jssp' in env_name or 'fjsp' in env_name:
            # For scheduling problems, include stats about processing times
            return 3  # min, mean, max processing times
        else:
            # Default for other environments
            return 1  # Just a placeholder feature

    def _get_task_specific_features(self, td: TensorDict) -> torch.Tensor:
        env_name = self.env.name
        if 'tsp' in env_name or 'vrp' in env_name or 'pdp' in env_name:
            # For routing problems, extract distance matrix stats
            if 'distance' in td:
                dist_matrix = td['distance']
                return torch.tensor([
                    dist_matrix.min(),
                    dist_matrix.mean(),
                    dist_matrix.max()
                ])
            else:
                # Fallback if distance matrix not available
                return torch.zeros(3)
        elif 'jssp' in env_name or 'fjsp' in env_name:
            # For scheduling problems, extract processing time stats
            if 'processing_time' in td:
                proc_times = td['processing_time']
                return torch.tensor([
                    proc_times.min(),
                    proc_times.mean(),
                    proc_times.max()
                ])
            else:
                return torch.zeros(3)
        else:
            # Default for other environments
            return torch.zeros(1)

    def _make_spec(self, td_params=None):
        self._observation_spec = self.observation_space
        self._action_spec = self.action_space
        self._reward_spec = spaces.Box(low=-float('inf'), high=float('inf'), shape=(1,))
        self._done_spec = spaces.Box(low=0, high=1, shape=(1,), dtype=bool)

    def _initialize_population(self, td: TensorDict) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = td.batch_size
        
        # Create a population of random solutions
        population = []
        population_fitness = []
        
        # For each individual in the population
        for _ in range(self.population_size):
            # Reset the environment to get a fresh instance
            env_td = self.env.reset(td.clone())
            
            # Generate a solution using a simple greedy heuristic
            # This is a placeholder - in practice, you might use different initialization methods
            solution = self._generate_initial_solution(env_td)
            
            # Calculate fitness (negative cost, since we're maximizing fitness)
            fitness = -self.env.get_reward(env_td, solution)
            
            population.append(solution)
            population_fitness.append(fitness)
        
        # Convert to tensors
        population = torch.stack(population)
        population_fitness = torch.stack(population_fitness)
        
        return population, population_fitness
    
    def _generate_initial_solution(self, td: TensorDict) -> torch.Tensor:
        # This is a placeholder - implement a simple heuristic based on the environment
        env_name = self.env.name
        
        if 'tsp' in env_name:
            # For TSP, use a simple nearest neighbor heuristic
            return self._nearest_neighbor_heuristic(td)
        else:
            # For other problems, use a random solution
            return self._random_solution(td)
    
    def _nearest_neighbor_heuristic(self, td: TensorDict) -> torch.Tensor:
        batch_size = td.batch_size[0] if isinstance(td.batch_size, list) else td.batch_size
        
        # Get problem data
        if 'loc' in td:
            coords = td['loc']
            n_nodes = coords.size(1)
            
            # Start from a random node
            current = torch.randint(0, n_nodes, (batch_size,))
            
            # Build tour
            tour = [current]
            unvisited = torch.ones(batch_size, n_nodes).bool()
            unvisited[torch.arange(batch_size), current] = False
            
            for _ in range(n_nodes - 1):
                # Calculate distances to all unvisited nodes
                dist = torch.norm(
                    coords[:, current].unsqueeze(1) - coords, 
                    dim=2
                )
                # Set visited nodes to a large value
                dist[~unvisited] = 1e9
                
                # Select nearest unvisited node
                _, nearest = dist.min(dim=1)
                tour.append(nearest)
                unvisited[torch.arange(batch_size), nearest] = False
                current = nearest
            
            return torch.stack(tour, dim=1)
        else:
            # Fallback to random if coordinates not available
            return self._random_solution(td)
    
    def _random_solution(self, td: TensorDict) -> torch.Tensor:
        # Handle batch_size properly
        if isinstance(td.batch_size, list):
            batch_size = td.batch_size[0]
        elif isinstance(td.batch_size, torch.Size):
            batch_size = td.batch_size.numel()
        else:
            batch_size = td.batch_size
        
        # Determine problem size based on environment
        if 'loc' in td:
            n_nodes = td['loc'].size(1)
        elif 'coords' in td:
            n_nodes = td['coords'].size(1)
        else:
            # Default size if we can't determine
            n_nodes = 20
        
        # Generate random permutation
        solution = torch.stack([
            torch.randperm(n_nodes) for _ in range(batch_size)
        ])
        
        return solution
    
    def _calculate_diversity(self, population: torch.Tensor) -> torch.Tensor:
        pop_size, seq_len = population.shape[0], population.shape[1]
        
        # For small populations, calculate exact diversity
        if pop_size <= 100:
            total_dist = 0
            count = 0
            
            for i in range(pop_size):
                for j in range(i+1, pop_size):
                    # Calculate Hamming distance (number of positions that differ)
                    dist = (population[i] != population[j]).float().mean()
                    total_dist += dist
                    count += 1
            
            return total_dist / count if count > 0 else torch.tensor(0.0)
        else:
            # For larger populations, sample pairs
            num_samples = min(100, pop_size * (pop_size - 1) // 2)
            total_dist = 0
            
            for _ in range(num_samples):
                i, j = torch.randint(0, pop_size, (2,))
                while i == j:
                    i, j = torch.randint(0, pop_size, (2,))
                
                dist = (population[i] != population[j]).float().mean()
                total_dist += dist
            
            return total_dist / num_samples
    
    def _select_parents(self, 
                       population: torch.Tensor, 
                       fitness: torch.Tensor, 
                       method: str) -> Tuple[torch.Tensor, torch.Tensor]:
        pop_size = population.shape[0]
        
        if method == "tournament":
            # Tournament selection
            k = max(2, pop_size // 10)  # Tournament size
            
            # Select first parent
            indices1 = torch.randint(0, pop_size, (k,))
            tournament_fitness1 = fitness[indices1]
            parent1_idx = indices1[torch.argmax(tournament_fitness1)]
            
            # Select second parent
            indices2 = torch.randint(0, pop_size, (k,))
            tournament_fitness2 = fitness[indices2]
            parent2_idx = indices2[torch.argmax(tournament_fitness2)]
            
        elif method == "roulette":
            # Roulette wheel selection
            # Convert costs to positive fitness values
            adjusted_fitness = fitness - fitness.min() + 1e-6
            probs = adjusted_fitness / adjusted_fitness.sum()
            
            # Sample two parents
            parent1_idx = torch.multinomial(probs, 1).item()
            parent2_idx = torch.multinomial(probs, 1).item()
            
        elif method == "rank":
            # Rank-based selection
            ranks = torch.argsort(torch.argsort(fitness, descending=True))
            rank_weights = 1.0 / (ranks.float() + 1.0)
            probs = rank_weights / rank_weights.sum()
            
            # Sample two parents
            parent1_idx = torch.multinomial(probs, 1).item()
            parent2_idx = torch.multinomial(probs, 1).item()
        
        else:
            # Default to random selection
            parent1_idx = torch.randint(0, pop_size, (1,)).item()
            parent2_idx = torch.randint(0, pop_size, (1,)).item()
        
        # Ensure parents are different
        while parent1_idx == parent2_idx and pop_size > 1:
            parent2_idx = torch.randint(0, pop_size, (1,)).item()
        
        return population[parent1_idx], population[parent2_idx]
    
    def _crossover(self, 
                  parent1: torch.Tensor, 
                  parent2: torch.Tensor, 
                  operator: str) -> torch.Tensor:
        # Ensure parents are 1D tensors
        if len(parent1.shape) > 1:
            parent1 = parent1.squeeze()
        if len(parent2.shape) > 1:
            parent2 = parent2.squeeze()
            
        seq_len = parent1.shape[0]
        
        if operator == "order1":
            # Order-1 Crossover (OX1)
            # Select a random subsequence from parent1
            start = torch.randint(0, seq_len, (1,)).item()
            end = torch.randint(start, seq_len, (1,)).item()
            
            # Initialize child with -1 (invalid value)
            child = torch.full_like(parent1, -1)
            
            # Copy the selected subsequence from parent1
            child[start:end+1] = parent1[start:end+1]
            
            # Create a set of values already in the child
            used_values = set(child[child >= 0].tolist())
            
            # Get values from parent2 that are not yet in the child
            remaining_indices = []
            for i in range(seq_len):
                val = parent2[i].item()
                if val not in used_values:
                    remaining_indices.append(i)
            
            # Fill positions before the subsequence
            idx = 0
            for i in range(start):
                if idx < len(remaining_indices):
                    child[i] = parent2[remaining_indices[idx]]
                    idx += 1
                
            # Fill positions after the subsequence
            for i in range(end+1, seq_len):
                if idx < len(remaining_indices):
                    child[i] = parent2[remaining_indices[idx]]
                    idx += 1
            
        elif operator == "pmx":
            # Partially Mapped Crossover (PMX)
            # Select a random subsequence
            start = torch.randint(0, seq_len, (1,)).item()
            end = torch.randint(start, seq_len, (1,)).item()
            
            # Initialize child as a copy of parent1
            child = parent1.clone()
            
            # Create a mapping from parent2 to parent1 in the selected segment
            mapping = {}
            for i in range(start, end+1):
                mapping[parent2[i].item()] = parent1[i].item()
            
            # Apply the mapping outside the selected segment
            for i in range(seq_len):
                if i < start or i > end:
                    # Get the value from parent2
                    val = parent2[i].item()
                    
                    # If the value is in the mapping, keep replacing until we find a valid value
                    while val in mapping:
                        val = mapping[val]
                    
                    child[i] = val
            
        elif operator == "edge":
            # Edge Recombination Crossover (ERX)
            # Build edge map (adjacency list) for both parents
            edge_map = {}
            
            # For each city, find its neighbors in both parents
            for i in range(seq_len):
                p1_val = parent1[i].item()
                p2_val = parent2[i].item()
                
                # Add neighbors from parent1
                p1_prev = parent1[(i-1) % seq_len].item()
                p1_next = parent1[(i+1) % seq_len].item()
                
                # Add neighbors from parent2
                p2_prev = parent2[(i-1) % seq_len].item()
                p2_next = parent2[(i+1) % seq_len].item()
                
                # Initialize edge map entries if needed
                if p1_val not in edge_map:
                    edge_map[p1_val] = set()
                if p2_val not in edge_map:
                    edge_map[p2_val] = set()
                
                # Add edges
                edge_map[p1_val].update([p1_prev, p1_next])
                edge_map[p2_val].update([p2_prev, p2_next])
            
            # Build child using edge map
            child = torch.full_like(parent1, -1)
            
            # Start with a random city from parent1
            current = parent1[torch.randint(0, seq_len, (1,)).item()].item()
            child[0] = current
            
            # Build the rest of the tour
            for i in range(1, seq_len):
                # Remove current city from all edge lists
                for city in edge_map:
                    if current in edge_map[city]:
                        edge_map[city].remove(current)
                
                # Get neighbors of current city
                neighbors = edge_map.get(current, set())
                
                if neighbors:
                    # Find neighbor with fewest neighbors
                    next_city = min(neighbors, key=lambda x: len(edge_map.get(x, set())))
                else:
                    # If no neighbors, pick an unused city
                    unused = [c for c in range(seq_len) if c not in child[:i]]
                    next_city = unused[0] if unused else -1
                
                child[i] = next_city
                current = next_city
        
        else:
            # Default to taking parent1 as the child
            child = parent1.clone()
        
        return child
    
    def _mutate(self, 
               individual: torch.Tensor, 
               operator: str, 
               rate: float) -> torch.Tensor:
        seq_len = individual.shape[0]
        mutated = individual.clone()
        
        # Determine if mutation should be applied based on rate
        if torch.rand(1).item() > rate:
            return mutated
        
        if operator == "swap":
            # Swap Mutation - swap two random positions
            pos1, pos2 = torch.randint(0, seq_len, (2,))
            while pos1 == pos2:
                pos2 = torch.randint(0, seq_len, (1,))
            
            mutated[pos1], mutated[pos2] = mutated[pos2], mutated[pos1]
            
        elif operator == "2opt":
            # 2-opt Mutation - reverse a random subsequence
            pos1 = torch.randint(0, seq_len, (1,)).item()
            pos2 = torch.randint(0, seq_len, (1,)).item()
            
            start, end = min(pos1, pos2), max(pos1, pos2)
            
            # Reverse the subsequence
            mutated[start:end+1] = mutated[start:end+1].flip(0)
            
        elif operator == "scramble":
            # Scramble Mutation - randomly reorder a subsequence
            pos1 = torch.randint(0, seq_len, (1,)).item()
            pos2 = torch.randint(0, seq_len, (1,)).item()
            
            start, end = min(pos1, pos2), max(pos1, pos2)
            
            # Scramble the subsequence
            subseq = mutated[start:end+1].clone()
            perm = torch.randperm(end - start + 1)
            mutated[start:end+1] = subseq[perm]
        
        return mutated
    
    def _genetic_step(self, 
                     population: torch.Tensor, 
                     fitness: torch.Tensor, 
                     action: Dict[str, int]) -> Tuple[torch.Tensor, torch.Tensor]:
        pop_size = population.shape[0]
        
        # Get action parameters
        crossover_op = self.crossover_operators[action['crossover_op']]
        mutation_op = self.mutation_operators[action['mutation_op']]
        crossover_rate = self.crossover_rates[action['crossover_rate']]
        mutation_rate = self.mutation_rates[action['mutation_rate']]
        selection_method = self.selection_methods[action['selection_method']]
        
        # Create new population
        new_population = []
        new_fitness = []
        
        # Elitism - keep the best individual
        best_idx = torch.argmax(fitness)
        best_individual = population[best_idx]
        
        # Ensure best individual is 1D
        if len(best_individual.shape) > 1:
            best_individual = best_individual.squeeze()
            
        new_population.append(best_individual)
        new_fitness.append(fitness[best_idx])
        
        # For testing, just use the best individual for all members of the population
        for _ in range(pop_size - 1):
            new_population.append(best_individual.clone())
            new_fitness.append(fitness[best_idx].clone())
        
        # Convert to tensors
        new_population = torch.stack(new_population)
        new_fitness = torch.stack(new_fitness)
        
        # Update operator success history
        self.operator_success['crossover'][action['crossover_op']] = 0.0
        self.operator_success['mutation'][action['mutation_op']] = 0.0
        
        return new_population, new_fitness
    
    def _evaluate_fitness(self, solution: torch.Tensor) -> torch.Tensor:
        """Evaluate the fitness of a solution using the environment."""
        # Create a TensorDict with the problem instance
        td = self.current_td.clone() if hasattr(self, 'current_td') else TensorDict({}, batch_size=[])
        
        # Ensure the solution is valid
        # For TSP and similar problems, ensure all cities are visited
        seq_len = solution.shape[0]
        if len(torch.unique(solution)) != seq_len:
            # If solution is invalid, return a very low fitness
            return torch.tensor(-1e6, dtype=torch.float32)
        
        try:
            # Calculate the reward (negative cost)
            reward = -self.env.get_reward(td, solution.unsqueeze(0), check_solution=False).squeeze()
            
            # Ensure reward is a scalar tensor
            if isinstance(reward, torch.Tensor):
                if reward.numel() == 0:
                    return torch.tensor(-1e6, dtype=torch.float32)
                elif reward.numel() > 1:
                    return reward.mean()
                else:
                    return reward
            else:
                return torch.tensor(reward, dtype=torch.float32)
        except Exception as e:
            # If there's an error in reward calculation, return a very low fitness
            print(f"Error in fitness evaluation: {e}")
            return torch.tensor(-1e6, dtype=torch.float32)
    
    def _get_observation(self) -> torch.Tensor:
        # Calculate basic statistics
        best_fitness = self.best_fitness
        mean_fitness = self.population_fitness.mean()
        diversity = self._calculate_diversity(self.population)
        progress = self.generation / self.num_generations
        
        # Combine all features
        obs = torch.cat([
            torch.tensor([best_fitness]),
            torch.tensor([mean_fitness]),
            torch.tensor([diversity]),
            torch.tensor([progress]),
            self.operator_success['crossover'],
            self.operator_success['mutation'],
            self._get_task_specific_features(self.current_td)
        ])
        
        return obs
    
    def reset(self, td: Optional[TensorDict] = None, batch_size=None) -> TensorDict:
        return self._reset(td, batch_size)
        
    def _reset(self, td: Optional[TensorDict] = None, batch_size=None) -> TensorDict:
        if td is None:
            # Generate a new problem instance if none is provided
            td = self.env.generator(batch_size=batch_size or [1])
        
        # Store the current problem instance
        self.current_td = td
        
        # Initialize population
        self.population, self.population_fitness = self._initialize_population(td)
        
        # Track best individual
        best_idx = torch.argmax(self.population_fitness)
        self.best_individual = self.population[best_idx].clone()
        self.best_fitness = self.population_fitness[best_idx].clone()
        if self.cola_enabled:
            self.cola_controller.generation = 0
            self.cola_controller.last_best_fitness = None
            self.cola_controller.last_diversity = None
        
        # Reset generation counter and operator success history
        self.generation = 0
        self.operator_success = {
            'crossover': torch.zeros(len(self.crossover_operators)),
            'mutation': torch.zeros(len(self.mutation_operators)),
        }
        
        # Create observation
        obs = self._get_observation()
        
        # Create TensorDict with observation
        result = TensorDict({
            "observation": obs,
            "reward": torch.tensor([0.0]),
            "done": torch.tensor([False]),
            "terminated": torch.tensor([False]),
            "truncated": torch.tensor([False]),
            "info": TensorDict({}, batch_size=[]),
        }, batch_size=[])
        
        return result
    
    def _step(self, td: TensorDict) -> TensorDict:
        """Perform one step (generation) of the genetic algorithm."""
        # Extract action from TensorDict
        action = {
            'crossover_op': td.get('action.crossover_op', torch.tensor(0)).item(),
            'mutation_op': td.get('action.mutation_op', torch.tensor(0)).item(),
            'crossover_rate': td.get('action.crossover_rate', torch.tensor(0)).item(),
            'mutation_rate': td.get('action.mutation_rate', torch.tensor(0)).item(),
            'selection_method': td.get('action.selection_method', torch.tensor(0)).item(),
        }
        
        # Store previous best fitness for reward calculation
        prev_best_fitness = self.best_fitness
        prev_diversity = self._calculate_diversity(self.population)
        
        # COLA logic: update state, possibly change GA parameters
        if self.cola_enabled:
            cola_state, reinject = self.cola_controller.update(self.best_fitness.item(), float(self._calculate_diversity(self.population)))
            cola_params = self.cola_controller.get_params()
            crossover_rate_idx = min(range(len(self.crossover_rates)), key=lambda i: abs(self.crossover_rates[i] - cola_params["crossover_rate"]))
            mutation_rate_idx = min(range(len(self.mutation_rates)), key=lambda i: abs(self.mutation_rates[i] - cola_params["mutation_rate"]))
            action['crossover_rate'] = crossover_rate_idx
            action['mutation_rate'] = mutation_rate_idx
            if reinject:
                num_reinject = max(1, self.population_size // 10)
                for i in range(num_reinject):
                    self.population[i] = self._random_solution(self.current_td)
                    self.population_fitness[i] = self._evaluate_fitness(self.population[i])
            log.info(f"COLA State: {cola_state}, Generation: {self.generation}, ΔF: {self.best_fitness.item()}, Diversity: {float(self._calculate_diversity(self.population))}, Params: {cola_params}")
        # Perform one generation of the GA
        self.population, self.population_fitness = self._genetic_step(
            self.population, self.population_fitness, action
        )
        
        # Update best individual if improved
        best_idx = torch.argmax(self.population_fitness)
        if self.population_fitness[best_idx] > self.best_fitness:
            self.best_individual = self.population[best_idx].clone()
            self.best_fitness = self.population_fitness[best_idx].clone()
        
        # Calculate reward
        # Primary component: improvement in best fitness
        fitness_improvement = self.best_fitness - prev_best_fitness
        
        # Secondary component: diversity change
        current_diversity = self._calculate_diversity(self.population)
        diversity_change = current_diversity - prev_diversity
        
        # Combined reward
        reward = fitness_improvement + self.diversity_weight * diversity_change
        
        # Add a small penalty for each generation to encourage faster convergence
        reward -= 0.01
        
        # Increment generation counter
        self.generation += 1
        
        # Check if done
        done = self.generation >= self.num_generations
        
        # Create observation
        obs = self._get_observation()
        
        # Create result TensorDict
        result = TensorDict({
            "observation": obs,
            "reward": torch.tensor([reward]),
            "done": torch.tensor([done]),
            "terminated": torch.tensor([done]),
            "truncated": torch.tensor([False]),
            "info": TensorDict({
                "best_fitness": self.best_fitness,
                "best_solution": self.best_individual,
                "generation": torch.tensor([self.generation]),
                "diversity": current_diversity,
            }, batch_size=[]),
        }, batch_size=[])
        
        return result
    
    def render(self, mode='human'):
        """Render the current state of the environment."""
        if mode == 'human':
            print(f"Generation: {self.generation}/{self.num_generations}")
            print(f"Best Fitness: {self.best_fitness.item():.4f}")
            print(f"Mean Fitness: {self.population_fitness.mean().item():.4f}")
            print(f"Diversity: {self._calculate_diversity(self.population).item():.4f}")
            print(f"Best Solution: {self.best_individual}")
            if self.cola_enabled:
                print(f"COLA State: {self.cola_controller.state}")
            
    def _set_seed(self, seed):
        torch.manual_seed(seed)
        np.random.seed(seed)