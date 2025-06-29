from functools import lru_cache, cached_property
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from tensordict import TensorDict
from torch import Tensor
from tqdm import trange

from rl4co.envs import RL4COEnvBase
from rl4co.models.common.constructive.nonautoregressive.decoder import (
    NonAutoregressiveDecoder,
)
from rl4co.utils.decoding import Sampling
from rl4co.utils.ops import batchify, get_distance_matrix, unbatchify


class ParticleSystem:
    """Implements Discrete Particle Swarm Optimization with Neural Guidance for routing problems.
    
    This is the core innovation: combining traditional PSO with neural heatmaps from learned models.
    The velocity update includes a novel neural guidance term:
    v = w*v + c1*r1*(pbest-x) + c2*r2*(gbest-x) + β*HeatMap
    
    Args:
        heatmap_logits: Neural heatmap from the encoder (log-scale guidance).
        n_particles: Number of particles in the swarm. Defaults to 20.
        w: Inertia weight controlling previous velocity influence. Defaults to 0.7.
        c1: Cognitive coefficient for personal best attraction. Defaults to 1.5.
        c2: Social coefficient for global best attraction. Defaults to 1.5.
        beta: Neural guidance coefficient for heatmap influence. Defaults to 0.1.
        use_local_search: Whether to use local search provided by the env. Defaults to False.
        use_nls: Whether to use neural-guided local search. Defaults to False.
        n_perturbations: Number of perturbations for neural-guided local search. Defaults to 5.
        local_search_params: Arguments passed to local search.
        perturbation_params: Arguments passed to perturbations for nls.
    """

    def __init__(
        self,
        heatmap_logits: Tensor,
        n_particles: int = 20,
        w: float = 0.7,  # Inertia weight
        c1: float = 1.5,  # Cognitive coefficient  
        c2: float = 1.5,  # Social coefficient
        beta: float = 0.1,  # Neural guidance coefficient (key innovation)
        use_local_search: bool = False,
        use_nls: bool = False,
        n_perturbations: int = 1,
        local_search_params: dict = {},
        perturbation_params: dict = {},
    ):
        self.batch_size = heatmap_logits.shape[0]
        self.n_particles = n_particles
        self.w = w  # Inertia weight
        self.c1 = c1  # Cognitive coefficient
        self.c2 = c2  # Social coefficient  
        self.beta = beta  # Neural guidance coefficient (novel contribution)

        # Neural heatmap provides learned problem structure
        self.heatmap_logits = heatmap_logits
        self.heatmap = torch.exp(heatmap_logits)  # Convert to probabilities

        # PSO state variables
        self.particles = None  # Current particle positions (solutions)
        self.velocities = None  # Particle velocities (for discrete space)
        self.pbest = None  # Personal best positions
        self.pbest_rewards = None  # Personal best rewards
        self.gbest = None  # Global best positions  
        self.gbest_rewards = None  # Global best rewards

        # Final results tracking: track best solution found across all iterations
        self.best_actions = None
        self.best_reward = None

        # Local search parameters (inherited from ACO pattern)
        self.use_local_search = use_local_search
        assert not (use_nls and not use_local_search), "use_nls requires use_local_search"
        self.use_nls = use_nls
        self.n_perturbations = n_perturbations
        self.local_search_params = local_search_params.copy()
        self.perturbation_params = perturbation_params.copy()

        self._batchindex = torch.arange(self.batch_size, device=heatmap_logits.device)

    def run(
        self,
        td_initial: TensorDict,
        env: RL4COEnvBase,
        n_iterations: int,
        decoding_kwargs: dict,
        disable_tqdm: bool = True,
    ) -> Tuple[Tensor, Tensor]:
        """Run the Neural-Guided PSO algorithm for a specified number of iterations.

        Args:
            td_initial: Initial state of the problem.
            env: Environment representing the problem.
            n_iterations: Number of iterations to run the algorithm.
            decoding_kwargs: Keyword arguments for decoding strategy.
            disable_tqdm: Whether to disable the tqdm progress bar.

        Returns:
            actions: The final actions chosen by the algorithm.
            rewards: The final rewards achieved by the algorithm.
        """
        pbar = trange(
            n_iterations,
            dynamic_ncols=True,
            desc="Running Neural-Guided PSO",
            disable=disable_tqdm,
        )

        # Initialize particles on first iteration
        if self.particles is None:
            self._initialize_swarm(td_initial, env, decoding_kwargs)

        for i in pbar:
            # Reset environment for this iteration
            td = td_initial.clone()
            self._one_iteration(td, env, decoding_kwargs)
            pbar.set_postfix({"reward": f"{self.best_reward.mean().item():.3f}"})

        return self.best_actions, self.best_reward

    def _initialize_swarm(self, td: TensorDict, env: RL4COEnvBase, decoding_kwargs: dict):
        """Initialize particle swarm with random solutions."""
        # Generate initial random solutions for particles
        td_expanded = batchify(td, self.n_particles)
        
        # Use a simple sampling decoder to generate diverse initial solutions
        decoder = Sampling(multistart=True) 
        _, actions, rewards = decoder(td_expanded, env, **decoding_kwargs)

        # Reshape from (batch_size * n_particles, ...) to (batch_size, n_particles, ...)
        self.particles = unbatchify(actions, self.n_particles)
        particle_rewards = unbatchify(rewards, self.n_particles)

        # Check validity and repair if necessary (should be rare with proper sampling)
        self.particles, particle_rewards = self._check_and_repair_solutions(
            self.particles, particle_rewards, td, env
        )

        # Initialize personal bests
        self.pbest = self.particles.clone()
        self.pbest_rewards = particle_rewards.clone()

        # Initialize global bests
        self.gbest_rewards, gbest_indices = self.pbest_rewards.max(dim=1)
        self.gbest = self.pbest.gather(
            1, gbest_indices[:, None, None].expand(-1, 1, self.pbest.shape[-1])
        ).squeeze(1)

        # Initialize velocities (represents swap sequences)
        self.velocities = torch.zeros_like(self.particles, dtype=torch.long)

        # Initialize overall best tracking
        self.best_actions = self.gbest.clone()
        self.best_reward = self.gbest_rewards.clone()

    def _one_iteration(self, td: TensorDict, env: RL4COEnvBase, decoding_kwargs: dict):
        """Run one iteration of the PSO algorithm with neural guidance."""
        # Update velocities with neural guidance (key innovation)
        self._update_velocities()
        
        # Update particle positions based on velocities
        self._update_positions()

        # Evaluate new positions
        td_expanded = batchify(td, self.n_particles)
        particles_flat = self.particles.view(-1, self.particles.shape[-1])
        rewards = env.get_reward(td_expanded, particles_flat)
        particle_rewards = unbatchify(rewards, self.n_particles)

        # Check validity and repair if necessary
        self.particles, particle_rewards = self._check_and_repair_solutions(
            self.particles, particle_rewards, td, env
        )

        # Apply local search if enabled
        if self.use_local_search:
            particles_flat = self.particles.view(-1, self.particles.shape[-1])
            repaired_rewards_flat = particle_rewards.view(-1)
            
            # Use env's local search
            improved_actions, improved_rewards = env.local_search(
                td_expanded, particles_flat, repaired_rewards_flat, **self.local_search_params
            )
            self.particles = unbatchify(improved_actions, self.n_particles)
            particle_rewards = unbatchify(improved_rewards, self.n_particles)

        # Update personal and global bests
        self._update_bests(particle_rewards)
        
        # Update overall best tracking
        best_current_reward, _ = particle_rewards.max(dim=1)
        update_mask = best_current_reward > self.best_reward
        if update_mask.any():
            best_particle_indices = particle_rewards.argmax(dim=1)
            best_current_actions = self.particles.gather(
                1, best_particle_indices[:, None, None].expand(-1, 1, self.particles.shape[-1])
            ).squeeze(1)
            
            self.best_actions[update_mask] = best_current_actions[update_mask]
            self.best_reward[update_mask] = best_current_reward[update_mask]

    def _update_velocities(self):
        """Update particle velocities based on swarm intelligence and neural guidance.
        
        This is the core innovation: v = w*v + c1*r1*(pbest-x) + c2*r2*(gbest-x) + β*HeatMap
        Velocity is represented as a sequence of swaps.
        """
        # Generate random coefficients
        r1 = torch.rand(self.batch_size, self.n_particles, 1, device=self.particles.device)
        r2 = torch.rand(self.batch_size, self.n_particles, 1, device=self.particles.device)
        
        # 1. Inertia Component (w*v)
        # Keep a fraction of the previous velocity (swap sequence)
        inertia_len = int(self.w * self.velocities.shape[-1])
        inertia = self.velocities[:, :, :inertia_len]

        # 2. Cognitive Component (c1*r1*(pbest-x))
        # Swaps to move particle towards its personal best
        cognitive_swaps = self._get_swap_sequence(self.particles, self.pbest)
        cognitive_len = (self.c1 * r1 * cognitive_swaps.shape[-1]).int()
        cognitive = self._sample_swaps(cognitive_swaps, cognitive_len)

        # 3. Social Component (c2*r2*(gbest-x))
        # Swaps to move particle towards the global best
        gbest_expanded = self.gbest.unsqueeze(1).expand_as(self.particles)
        social_swaps = self._get_swap_sequence(self.particles, gbest_expanded)
        social_len = (self.c2 * r2 * social_swaps.shape[-1]).int()
        social = self._sample_swaps(social_swaps, social_len)
        
        # 4. Neural Guidance Component (β*HeatMap)
        # Swaps guided by the neural heatmap
        neural_swaps = self._get_neural_guided_swaps()
        neural_len = int(self.beta * neural_swaps.shape[-1])
        neural = self._sample_swaps(neural_swaps, neural_len)
        
        # Combine components to form the new velocity
        self.velocities = torch.cat([inertia, cognitive, social, neural], dim=-1)

    def _update_positions(self):
        """Update particle positions by applying the swap sequences in velocities."""
        for b in range(self.batch_size):
            for p in range(self.n_particles):
                particle = self.particles[b, p]
                velocity = self.velocities[b, p]
                
                # Apply the sequence of swaps
                for swap_idx in range(0, len(velocity), 2):
                    i, j = velocity[swap_idx], velocity[swap_idx+1]
                    if i == 0 and j == 0: continue # Skip padding
                    particle[i], particle[j] = particle[j], particle[i]
                
                self.particles[b, p] = particle

    def _get_swap_sequence(self, current: Tensor, target: Tensor) -> Tensor:
        """Calculate the sequence of swaps to transform `current` tour into `target` tour."""
        batch_size, n_particles, n_nodes = current.shape
        
        # Create a mapping from node value to its position for the target tensor
        target_pos = torch.zeros_like(target)
        target_pos.scatter_(2, target, torch.arange(n_nodes, device=target.device).expand(batch_size, n_particles, -1))

        swaps = []
        # This is difficult to vectorize cleanly, so we loop.
        for b in range(batch_size):
            for p in range(n_particles):
                current_p = current[b, p].clone()
                target_p = target[b, p]
                target_pos_p = target_pos[b, p]
                
                particle_swaps = []
                for i in range(n_nodes):
                    if current_p[i] != target_p[i]:
                        # Find the node that should be at position i
                        correct_node = target_p[i]
                        # Find the current position of that node
                        current_pos_of_correct_node = (current_p == correct_node).nonzero().item()
                        
                        # Swap the nodes
                        current_p[i], current_p[current_pos_of_correct_node] = current_p[current_pos_of_correct_node], current_p[i]
                        particle_swaps.extend([i, current_pos_of_correct_node])
                swaps.append(torch.tensor(particle_swaps, device=current.device, dtype=torch.long))

        # Pad the swaps to be of the same length for tensor conversion
        max_len = max(len(s) for s in swaps) if swaps else 0
        swaps_padded = [F.pad(s, (0, max_len - len(s))) for s in swaps]
        
        return torch.stack(swaps_padded).view(batch_size, n_particles, -1) if swaps else torch.zeros(batch_size, n_particles, 0, device=current.device, dtype=torch.long)

    def _get_neural_guided_swaps(self) -> Tensor:
        """Generate promising swaps based on the neural heatmap."""
        batch_size, n_nodes, _ = self.heatmap.shape
        
        # Sample edges from the heatmap distribution
        # We want to sample `n_nodes` edges for each batch item as a heuristic
        num_samples = n_nodes 
        heatmap_dist = torch.distributions.Categorical(logits=self.heatmap.view(batch_size, -1))
        sampled_indices = heatmap_dist.sample((self.n_particles, num_samples)).permute(1,0,2) # (batch, n_particles, num_samples)
        
        # Convert flat indices to (row, col) edge indices
        rows = sampled_indices // n_nodes
        cols = sampled_indices % n_nodes
        
        # Create swap sequences from these edges. The simplest is just the edges themselves.
        # This represents swapping the nodes at the ends of the sampled edges.
        swaps = torch.stack([rows, cols], dim=-1).view(batch_size, self.n_particles, -1)
        return swaps
    
    def _sample_swaps(self, swaps: Tensor, k: int) -> Tensor:
        """Sample k swaps from a sequence of swaps."""
        if k <= 0 or swaps.shape[-1] == 0:
            return torch.empty(self.batch_size, self.n_particles, 0, device=swaps.device, dtype=torch.long)
        
        # Ensure k is not larger than the number of available swaps
        k = min(k, swaps.shape[-1] // 2) * 2 # ensure we get pairs of swaps
        
        # For now, just truncate. A random sampling would be better.
        return swaps[:, :, :k]

    def _check_and_repair_solutions(self, particles, rewards, td, env):
        """Check solution validity and repair if necessary."""
        # Get validity from the environment
        is_valid = env.check_solution_validity(td.expand(self.n_particles, -1), particles.view(-1, particles.shape[-1]))
        
        if not is_valid.all():
            invalid_particles_mask = ~is_valid.view(self.batch_size, self.n_particles)
            
            # Flatten only the invalid particles for repair
            particles_to_repair = particles[invalid_particles_mask]
            td_to_repair = td.expand(self.n_particles, -1)[is_valid.view(-1) == False]

            # The environment's repair function is the source of truth.
            repaired_actions = env.repair_solution(td_to_repair, particles_to_repair)
            
            # Re-evaluate rewards for repaired solutions
            repaired_rewards = env.get_reward(td_to_repair, repaired_actions)

            # Update the original particle and reward tensors
            particles[invalid_particles_mask] = repaired_actions
            rewards[invalid_particles_mask] = repaired_rewards
            
        return particles, rewards

    def _update_bests(self, current_rewards: Tensor):
        """Update personal and global bests."""
        # Update personal best
        pbest_update_mask = current_rewards > self.pbest_rewards
        self.pbest[pbest_update_mask] = self.particles[pbest_update_mask]
        self.pbest_rewards[pbest_update_mask] = current_rewards[pbest_update_mask]

        # Update global best from new personal bests
        new_gbest_rewards, new_gbest_indices = self.pbest_rewards.max(dim=1)
        gbest_update_mask = new_gbest_rewards > self.gbest_rewards
        
        if gbest_update_mask.any():
            self.gbest_rewards[gbest_update_mask] = new_gbest_rewards[gbest_update_mask]
            
            # Gather the best particles
            best_pbest = self.pbest.gather(
                1, new_gbest_indices[:, None, None].expand(-1, 1, self.pbest.shape[-1])
            ).squeeze(1)
            self.gbest[gbest_update_mask] = best_pbest[gbest_update_mask]

    def local_search(
        self, td: TensorDict, env: RL4COEnvBase, actions: Tensor, decoding_kwargs: dict
    ) -> Tuple[Tensor, Tensor]:
        """Placeholder for local search logic."""
        # This method is now simplified since the environment handles LS
        rewards = env.get_reward(td, actions)
        return env.local_search(td, actions, rewards, **self.local_search_params)

    @cached_property  
    def heatmap_dist(self) -> torch.Tensor:
        """Compute distance matrix from heatmap for analysis."""
        heatmap = self.heatmap.detach().cpu() + 1e-10
        heatmap_dist = 1 / (heatmap / heatmap.max(-1, keepdim=True)[0] + 1e-5)
        heatmap_dist[
            :, torch.arange(heatmap_dist.shape[1]), torch.arange(heatmap_dist.shape[2])
        ] = 0
        return heatmap_dist 