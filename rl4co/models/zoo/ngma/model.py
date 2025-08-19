import math
from typing import Optional

import torch
from tensordict import TensorDict
from torch.utils.data import DataLoader

from rl4co.envs import CVRPEnv, RL4COEnvBase
from rl4co.models.zoo.am import AttentionModel, AttentionModelPolicy
from rl4co.utils.pylogger import get_pylogger

log = get_pylogger(__name__)


class NGMA:
    """Neural-Guided Memetic Algorithm (NGMA) for solving CVRP.

    This algorithm uses a pre-trained Attention Model to guide the search of a
    Genetic Algorithm. It incorporates concepts from several state-of-the-art
    methods in the rl4co zoo:
    - POMO-inspired population initialization.
    - Neural-Guided Crossover using the Attention Model's policy.
    - Policy-Guided Mutation to repair weak links in solutions.
    - A local search operator as the "memetic" improvement step.

    Args:
        env (RL4COEnvBase): The environment to solve, expected to be CVRP.
        policy (AttentionModelPolicy): A pre-trained Attention Model policy.
        population_size (int): The size of the population in the GA.
        num_generations (int): The number of generations to run the GA.
        elite_size (int): The number of best solutions to carry over to the next generation.
        mutation_rate (float): The probability of mutating an individual.
        local_search_freq (int): The number of generations between local search phases.
            If 0, local search is only applied to the final best solution.
        use_local_search (bool): Whether to use local search. If False, no local search will be applied.
        verbose (bool): Whether to log progress.
    """

    def __init__(
        self,
        env: RL4COEnvBase,
        policy: AttentionModelPolicy,
        population_size: int = 100,
        num_generations: int = 50,
        elite_size: int = 10,
        mutation_rate: float = 0.1,
        local_search_freq: int = 5,
        use_local_search: bool = False,
        verbose: bool = True,
    ):
        assert isinstance(
            env, CVRPEnv
        ), "NGMA currently only supports CVRPEnv."
        self.env = env
        self.policy = policy
        self.policy.eval()  # Set policy to evaluation mode

        # GA parameters
        self.population_size = population_size
        self.num_generations = num_generations
        self.elite_size = elite_size
        self.mutation_rate = mutation_rate
        self.local_search_freq = local_search_freq
        self.use_local_search = use_local_search
        self.verbose = verbose

        # Pre-trained model components
        self.encoder = self.policy.encoder
        self.decoder = self.policy.decoder

        # Try to load local search operator if requested
        self.local_search = None
        if self.use_local_search:
            try:
                from rl4co.envs.routing.cvrp.local_search import CVRP_2_OPT
                self.local_search = CVRP_2_OPT(self.env)
                log.info("Successfully loaded HGS-CVRP local search operator.")
            except (ImportError, AssertionError) as e:
                log.warning(f"Could not load HGS-CVRP local search operator: {e}")
                log.warning("Local search will be disabled.")
                self.use_local_search = False

    def solve(self, td: TensorDict):
        """Main method to run the NGMA and solve the problem instance."""
        # --- 1. Intelligent Population Initialization ---
        population, rewards = self._initialize_population(td)
        best_reward_overall = rewards.max()
        best_solution_overall = population[rewards.argmax()]

        if self.verbose:
            log.info(f"Initial best reward: {best_reward_overall.item():.4f}")

        # --- 2. Main Genetic Algorithm Loop ---
        for gen in range(self.num_generations):
            # Sort population by fitness (reward)
            sorted_indices = rewards.argsort(descending=True)
            population = population[sorted_indices]
            rewards = rewards[sorted_indices]

            if rewards[0] > best_reward_overall:
                best_reward_overall = rewards[0]
                best_solution_overall = population[0]

            if self.verbose:
                log.info(
                    f"Generation {gen+1}/{self.num_generations} | "
                    f"Best Reward: {rewards[0].item():.4f} | "
                    f"Avg Reward: {rewards.mean().item():.4f}"
                )

            # --- Elitism: Carry over the best solutions ---
            next_population = [population[i] for i in range(self.elite_size)]

            # --- Crossover and Mutation ---
            for _ in range(self.elite_size, self.population_size):
                # Tournament selection
                p1_idx = self._tournament_selection(rewards)
                p2_idx = self._tournament_selection(rewards)
                parent1, parent2 = population[p1_idx], population[p2_idx]

                # Neural-Guided Crossover
                child = self._neural_crossover(td, parent1, parent2)

                # Policy-Guided Mutation
                if torch.rand(1) < self.mutation_rate:
                    child = self._policy_guided_mutation(td, child)

                next_population.append(child)

            population = torch.stack(next_population)
            rewards = self.env.get_reward(td, population)

            # --- 4. Memetic Step: Local Search ---
            if self.use_local_search and self.local_search and self.local_search_freq > 0 and (gen + 1) % self.local_search_freq == 0:
                if self.verbose:
                    log.info("--- Applying Local Search ---")
                # Apply to the top `elite_size` individuals
                ls_indices = torch.arange(self.elite_size)
                improved_td, _ = self.local_search(
                    td.select(ls_indices), population[ls_indices]
                )
                population[ls_indices] = improved_td["solution"]
                rewards[ls_indices] = improved_td["reward"]

        # Final local search on the best solution found
        if self.use_local_search and self.local_search:
            if self.verbose:
                log.info("--- Applying Final Local Search ---")
            best_td = td.select([0])
            best_td["solution"] = best_solution_overall.unsqueeze(0)
            improved_td, improved_reward = self.local_search(best_td, best_td["solution"])
            
            final_solution = improved_td["solution"].squeeze(0)
            final_reward = improved_reward.squeeze(0)
        else:
            final_solution = best_solution_overall
            final_reward = best_reward_overall

        if self.verbose:
            log.info(f"Final best reward: {final_reward.item():.4f}")

        return final_solution, final_reward

    def _initialize_population(self, td: TensorDict):
        """POMO-inspired initialization"""
        if self.verbose:
            log.info("Initializing population with POMO-style multi-start policy...")

        # Get problem size
        num_loc = td["locs"].shape[-2] - 1  # Excluding depot
        num_starts = min(num_loc, self.population_size)
        
        if self.verbose:
            log.info(f"Initializing with {num_starts} different starting nodes")
        
        # Initialize population
        population = []
        
        with torch.no_grad():
            # Encode the input
            embeddings, _ = self.encoder(td)
            
            # Use greedy decoding for the first part of the population
            for i in range(min(num_starts, self.population_size)):
                # Create a fresh environment state for each solution
                current_td = self.env.reset(batch_size=[1])
                current_td = current_td.to(td.device)
                
                actions = []
                
                # Set different start node for POMO-style initialization if possible
                if hasattr(self.env, "set_start_node"):
                    current_td = self.env.set_start_node(current_td, i % num_loc)
                
                # Autoregressive decoding
                while not current_td["done"].all():
                    logits = self.policy(current_td, embeddings)
                    action = logits.argmax(-1)
                    actions.append(action)
                    current_td = self.env.step(current_td.clone().set("action", action))["next"]
                
                solution = torch.cat(actions)
                population.append(solution)
            
            # Use sampling for the rest of the population if needed
            for i in range(self.population_size - min(num_starts, self.population_size)):
                # Create a fresh environment state for each solution
                current_td = self.env.reset(batch_size=[1])
                current_td = current_td.to(td.device)
                
                actions = []
                
                # Autoregressive decoding with sampling
                while not current_td["done"].all():
                    logits = self.policy(current_td, embeddings)
                    probs = torch.softmax(logits, dim=-1)
                    action = torch.multinomial(probs, 1).squeeze(-1)
                    actions.append(action)
                    current_td = self.env.step(current_td.clone().set("action", action))["next"]
                
                solution = torch.cat(actions)
                population.append(solution)
        
        population = torch.stack(population)
        rewards = self.env.get_reward(td, population)

        return population, rewards

    def _tournament_selection(self, rewards: torch.Tensor, k: int = 5) -> int:
        """Select an individual using tournament selection."""
        indices = torch.randint(len(rewards), (k,))
        best_idx = -1
        best_reward = -1e9
        for idx in indices:
            if rewards[idx] > best_reward:
                best_reward = rewards[idx]
                best_idx = idx
        return best_idx

    @torch.no_grad()
    def _neural_crossover(
        self, td: TensorDict, parent1: torch.Tensor, parent2: torch.Tensor
    ) -> torch.Tensor:
        """Autoregressively construct a child solution using the policy,
        constrained by the union of parents' genes."""

        # 1. Precompute embeddings
        td_single = td.select([0])  # Work with a single instance
        embeddings, _ = self.encoder(td_single)
        cached_embeds = self.decoder._precompute_cache(embeddings)

        # 2. Setup decoding state - create fresh environment state
        current_td = self.env.reset(batch_size=[1])
        current_td = current_td.to(td.device)
        
        # Genes from parents (ignore depot 0)
        genes1 = set(parent1[parent1 > 0].tolist())
        genes2 = set(parent2[parent2 > 0].tolist())
        available_genes = genes1.union(genes2)

        child_actions = []
        
        # 3. Autoregressive decoding loop
        while not current_td["done"].all():
            # Create constraint mask from parent genes
            gene_mask = torch.zeros_like(current_td["action_mask"], dtype=torch.bool)
            gene_list = list(available_genes)
            if gene_list:  # Only set mask if there are genes available
                gene_mask[..., gene_list] = True
                
                # Combine with problem constraints
                custom_mask = current_td["action_mask"] & gene_mask

                # If no action is possible from parents' genes, fallback to original mask
                if not custom_mask.any():
                    custom_mask = current_td["action_mask"]
            else:
                # If no genes left, use original mask
                custom_mask = current_td["action_mask"]
            
            # Get log-probabilities from the policy
            log_p, _ = self.decoder._get_log_p(cached_embeds, current_td, mask=custom_mask)
            action = log_p.argmax(-1) # Greedy selection
            
            child_actions.append(action)
            if action.item() > 0:  # Only remove non-depot genes
                available_genes.discard(action.item())
            current_td = self.env.step(current_td.clone().set("action", action))["next"]

        return torch.cat(child_actions, dim=-1)

    @torch.no_grad()
    def _policy_guided_mutation(self, td: TensorDict, solution: torch.Tensor):
        """Identify a weak link using the policy, destroy a part of the
        solution, and repair it using the policy."""

        td_single = td.select([0])
        
        # 1. Evaluate the solution to find weak links
        # Encode the input
        embeddings, _ = self.encoder(td_single)
        
        # Create fresh environment state
        current_td = self.env.reset(batch_size=[1])
        current_td = current_td.to(td.device)
        
        # Replay the solution to get log-likelihoods
        log_likelihoods = []
        
        for action in solution:
            logits = self.policy(current_td, embeddings)
            log_prob = torch.log_softmax(logits, dim=-1)
            log_likelihoods.append(log_prob[0, action])
            current_td = self.env.step(current_td.clone().set("action", action.unsqueeze(0)))["next"]
        
        log_likelihoods = torch.tensor(log_likelihoods, device=td.device)
        
        # Don't mutate the depot return
        log_likelihoods[solution == 0] = 0
        
        # Find the weakest link (lowest log-likelihood)
        weakest_link_idx = log_likelihoods.argmin()
        
        # 2. Destroy a small window around the weak link
        window_size = 3 
        start = max(0, weakest_link_idx - window_size // 2)
        end = min(len(solution), start + window_size)
        
        destroyed_nodes = set(solution[start:end].tolist())
        # ensure we don't remove the depot if it's part of the sequence
        destroyed_nodes.discard(0) 

        # Create a partial solution
        partial_solution = torch.cat([solution[:start], solution[end:]])
        
        # 3. Repair the solution using the policy
        # Reset the environment with fresh state
        current_td = self.env.reset(batch_size=[1])
        current_td = current_td.to(td.device)
        
        # Fast-forward to the repair point
        for i in range(start):
            action = partial_solution[i].unsqueeze(0)
            current_td = self.env.step(current_td.clone().set("action", action))["next"]
        
        # Precompute embeddings for repair
        embeddings, _ = self.encoder(current_td)
        cached_embeds = self.decoder._precompute_cache(embeddings)

        repaired_actions = []
        
        # Autoregressively repair the destroyed part
        while len(destroyed_nodes) > 0 and not current_td["done"].all():
            # Create constraint mask from destroyed nodes
            repair_mask = torch.zeros_like(current_td["action_mask"], dtype=torch.bool)
            repair_list = list(destroyed_nodes)
            if repair_list:  # Only set mask if there are nodes to repair
                repair_mask[..., repair_list] = True
                
                # Combine with problem constraints
                custom_mask = current_td["action_mask"] & repair_mask

                if not custom_mask.any():
                    # If no repair node is feasible, use original mask
                    custom_mask = current_td["action_mask"]
            else:
                # If no nodes left to repair, use original mask
                custom_mask = current_td["action_mask"]

            log_p, _ = self.decoder._get_log_p(cached_embeds, current_td, mask=custom_mask)
            action = log_p.argmax(-1)
            
            repaired_actions.append(action)
            if action.item() > 0:  # Only remove non-depot nodes
                destroyed_nodes.discard(action.item())
            current_td = self.env.step(current_td.clone().set("action", action))["next"]

        # Continue the solution if not done
        while not current_td["done"].all():
            log_p, _ = self.decoder._get_log_p(cached_embeds, current_td)
            action = log_p.argmax(-1)
            repaired_actions.append(action)
            current_td = self.env.step(current_td.clone().set("action", action))["next"]

        repaired_actions = torch.cat(repaired_actions)
        
        # Reconstruct final solution
        new_solution = torch.cat([solution[:start], repaired_actions])
        
        return new_solution
        

def main():
    """Example of how to use the NGMA solver."""
    log.info("Starting NGMA example for CVRP")

    # --- 1. Setup Environment and Data ---
    env = CVRPEnv(generator_params={"num_loc": 21})
    td = env.reset(batch_size=[1])

    # --- 2. Load Pre-trained Policy ---
    # In a real scenario, you would load a model trained on CVRP.
    # Here, we instantiate a new one for demonstration purposes.
    log.info("Instantiating a new AttentionModel (pre-training recommended)")
    policy = AttentionModel(env).policy

    # --- 3. Instantiate and run the NGMA Solver ---
    ngma_solver = NGMA(
        env,
        policy,
        population_size=50,
        num_generations=10,
        elite_size=5,
        local_search_freq=2,
        use_local_search=False,  # Disable local search by default
    )
    
    log.info("Solving CVRP instance with NGMA...")
    best_solution, best_reward = ngma_solver.solve(td)

    # --- 4. Print Results ---
    log.info("NGMA solving finished.")
    log.info(f"Best reward found: {best_reward.item():.4f}")
    log.info(f"Best solution: {best_solution.tolist()}")
    
    # Check solution validity
    final_reward = env.get_reward(td.select([0]), best_solution.unsqueeze(0))
    print(f"Final reward check: {final_reward.item():.4f}")
    assert torch.allclose(best_reward, final_reward)


if __name__ == "__main__":
    main() 