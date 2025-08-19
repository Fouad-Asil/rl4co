import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union

from tensordict.tensordict import TensorDict
from torchrl.envs import EnvBase

from rl4co.envs.common.base import RL4COEnvBase
from rl4co.envs.ga.controller import GAControllerEnv
from rl4co.models.rl.common.base import RL4COLitModule
from rl4co.utils.pylogger import get_pylogger

log = get_pylogger(__name__)


class RLAGAPolicy(nn.Module):
    """
    Policy network for the RL-AGA algorithm.
    
    This network takes the state of the GA population and outputs action probabilities
    for controlling the GA's operators and parameters.
    
    Args:
        input_dim: Dimension of the input observation
        hidden_dim: Dimension of hidden layers
        num_crossover_ops: Number of crossover operators
        num_mutation_ops: Number of mutation operators
        num_crossover_rates: Number of crossover rates
        num_mutation_rates: Number of mutation rates
        num_selection_methods: Number of selection methods
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_crossover_ops: int = 3,
        num_mutation_ops: int = 3,
        num_crossover_rates: int = 5,
        num_mutation_rates: int = 6,
        num_selection_methods: int = 3,
    ):
        super().__init__()
        
        # Shared encoder network
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        # Action heads for different GA parameters
        self.crossover_op_head = nn.Linear(hidden_dim, num_crossover_ops)
        self.mutation_op_head = nn.Linear(hidden_dim, num_mutation_ops)
        self.crossover_rate_head = nn.Linear(hidden_dim, num_crossover_rates)
        self.mutation_rate_head = nn.Linear(hidden_dim, num_mutation_rates)
        self.selection_method_head = nn.Linear(hidden_dim, num_selection_methods)
        
    def forward(self, obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass of the policy network."""
        # Encode observation
        x = self.encoder(obs)
        
        # Get action logits from each head
        crossover_op_logits = self.crossover_op_head(x)
        mutation_op_logits = self.mutation_op_head(x)
        crossover_rate_logits = self.crossover_rate_head(x)
        mutation_rate_logits = self.mutation_rate_head(x)
        selection_method_logits = self.selection_method_head(x)
        
        # Convert logits to probabilities
        crossover_op_probs = F.softmax(crossover_op_logits, dim=-1)
        mutation_op_probs = F.softmax(mutation_op_logits, dim=-1)
        crossover_rate_probs = F.softmax(crossover_rate_logits, dim=-1)
        mutation_rate_probs = F.softmax(mutation_rate_logits, dim=-1)
        selection_method_probs = F.softmax(selection_method_logits, dim=-1)
        
        return {
            'crossover_op': {
                'logits': crossover_op_logits,
                'probs': crossover_op_probs,
            },
            'mutation_op': {
                'logits': mutation_op_logits,
                'probs': mutation_op_probs,
            },
            'crossover_rate': {
                'logits': crossover_rate_logits,
                'probs': crossover_rate_probs,
            },
            'mutation_rate': {
                'logits': mutation_rate_logits,
                'probs': mutation_rate_probs,
            },
            'selection_method': {
                'logits': selection_method_logits,
                'probs': selection_method_probs,
            },
        }
    
    def sample_action(self, obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Sample actions from the policy."""
        # Ensure obs has the right shape (batch_size, input_dim)
        if len(obs.shape) == 1:
            obs = obs.unsqueeze(0)  # Add batch dimension if missing
            
        output = self.forward(obs)
        
        # Sample actions from each distribution
        actions = {}
        log_probs = {}
        
        for key in output:
            probs = output[key]['probs']
            action = torch.multinomial(probs, 1).squeeze(-1)
            log_prob = torch.log(probs.gather(1, action.unsqueeze(-1))).squeeze(-1)
            
            actions[key] = action
            log_probs[key] = log_prob
        
        return {
            'actions': actions,
            'log_probs': log_probs,
        }
    
    def evaluate_actions(self, 
                        obs: torch.Tensor, 
                        actions: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Evaluate actions and return log probabilities and entropy."""
        output = self.forward(obs)
        
        log_probs = {}
        entropy = {}
        
        for key in output:
            probs = output[key]['probs']
            action = actions[key]
            
            # Calculate log probability
            log_prob = torch.log(probs.gather(1, action.unsqueeze(-1))).squeeze(-1)
            
            # Calculate entropy
            ent = -(probs * torch.log(probs + 1e-10)).sum(-1)
            
            log_probs[key] = log_prob
            entropy[key] = ent
        
        # Combine log probabilities and entropy
        combined_log_prob = sum(log_probs.values())
        combined_entropy = sum(entropy.values())
        
        return {
            'log_probs': log_probs,
            'combined_log_prob': combined_log_prob,
            'entropy': entropy,
            'combined_entropy': combined_entropy,
        }


class RLAGACritic(nn.Module):
    """
    Critic network for the RL-AGA algorithm.
    
    This network estimates the value function for the current state.
    
    Args:
        input_dim: Dimension of the input observation
        hidden_dim: Dimension of hidden layers
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
    ):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Forward pass of the critic network."""
        return self.network(obs)


class RLAGA(RL4COLitModule):
    """
    Reinforcement Learning-Guided Adaptive Genetic Algorithm (RL-AGA) model.
    
    This model uses PPO to train a policy that controls the parameters of a genetic algorithm
    to optimize solutions for combinatorial optimization problems.
    
    Args:
        env: The underlying RL4CO environment
        population_size: Size of the GA population
        num_generations: Maximum number of generations per episode
        crossover_operators: List of crossover operator names
        mutation_operators: List of mutation operators
        crossover_rates: List of possible crossover rates
        mutation_rates: List of possible mutation rates
        selection_methods: List of selection methods
        hidden_dim: Dimension of hidden layers in the policy and critic networks
        clip_range: PPO clip range
        ppo_epochs: Number of PPO epochs
        mini_batch_size: Size of mini-batches for PPO updates
        vf_lambda: Value function loss coefficient
        entropy_lambda: Entropy bonus coefficient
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
        hidden_dim: int = 128,
        clip_range: float = 0.2,
        ppo_epochs: int = 4,
        mini_batch_size: int = 64,
        vf_lambda: float = 0.5,
        entropy_lambda: float = 0.01,
        diversity_weight: float = 0.1,
        **kwargs,
    ):
        # Create GA controller environment
        ga_env = GAControllerEnv(
            env=env,
            population_size=population_size,
            num_generations=num_generations,
            crossover_operators=crossover_operators,
            mutation_operators=mutation_operators,
            crossover_rates=crossover_rates,
            mutation_rates=mutation_rates,
            selection_methods=selection_methods,
            diversity_weight=diversity_weight,
        )
        
        # Get input dimension from observation space
        input_dim = ga_env.observation_space.shape[0]
        
        # Create policy network
        policy = RLAGAPolicy(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_crossover_ops=len(crossover_operators),
            num_mutation_ops=len(mutation_operators),
            num_crossover_rates=len(crossover_rates),
            num_mutation_rates=len(mutation_rates),
            num_selection_methods=len(selection_methods),
        )
        
        # Create critic network
        critic = RLAGACritic(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
        )
        
        # Initialize RL4COLitModule
        super().__init__(
            env=ga_env,
            policy=policy,
            **kwargs,
        )
        
        self.critic = critic
        self.automatic_optimization = False  # PPO uses custom optimization routine
        
        # PPO hyperparameters
        self.ppo_cfg = {
            "clip_range": clip_range,
            "ppo_epochs": ppo_epochs,
            "mini_batch_size": mini_batch_size,
            "vf_lambda": vf_lambda,
            "entropy_lambda": entropy_lambda,
            "normalize_adv": True,
            "max_grad_norm": 0.5,
        }
        
        # Store GA parameters
        self.ga_params = {
            "population_size": population_size,
            "num_generations": num_generations,
            "crossover_operators": crossover_operators,
            "mutation_operators": mutation_operators,
            "crossover_rates": crossover_rates,
            "mutation_rates": mutation_rates,
            "selection_methods": selection_methods,
            "diversity_weight": diversity_weight,
        }
    
    def configure_optimizers(self):
        """Configure optimizers for policy and critic networks."""
        parameters = list(self.policy.parameters()) + list(self.critic.parameters())
        return super().configure_optimizers(parameters)
    
    def forward(self, td: TensorDict, env: EnvBase = None, phase: str = "train"):
        """Forward pass of the model."""
        # Get observation from TensorDict
        obs = td.get("observation")
        
        # Ensure obs has the right shape (batch_size, input_dim)
        if len(obs.shape) == 1:
            obs = obs.unsqueeze(0)  # Add batch dimension if missing
            
        # Sample actions from policy
        action_dict = self.policy.sample_action(obs)
        
        # Extract actions and log probabilities
        actions = action_dict['actions']
        log_probs = action_dict['log_probs']
        
        # Combine log probabilities
        combined_log_prob = sum(log_probs.values())
        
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
        step_td = env.step(action_td)
        
        # Get reward from next state
        if "next" in step_td:
            next_td = step_td.get("next")
            reward = next_td.get("reward", torch.tensor([0.0]))
        else:
            # Default reward if not available
            reward = torch.tensor([0.0])
        
        return {
            "actions": actions,
            "log_likelihood": combined_log_prob,
            "reward": reward.squeeze(-1),
        }
    
    def shared_step(self, batch, batch_idx, phase, dataloader_idx=None):
        """Shared step for training and evaluation."""
        # Reset environment with batch
        td = self.env.reset(batch)
        
        if phase == "train":
            # Collect rollout data
            rollout_data = []
            
            # Initial observation
            obs = td.get("observation")
            
            # Rollout loop
            done = False
            while not done:
                # Sample action from policy
                action_dict = self.policy.sample_action(obs)
                actions = action_dict['actions']
                log_probs = action_dict['log_probs']
                combined_log_prob = sum(log_probs.values())
                
                # Create action TensorDict
                action_td = TensorDict({
                    "action": TensorDict({
                        "crossover_op": actions['crossover_op'],
                        "mutation_op": actions['mutation_op'],
                        "crossover_rate": actions['crossover_rate'],
                        "mutation_rate": actions['mutation_rate'],
                        "selection_method": actions['selection_method'],
                    }, batch_size=obs.shape[0:1]),
                }, batch_size=obs.shape[0:1])
                
                # Step environment
                next_td = self.env.step(action_td)
                next_obs = next_td.get("observation")
                reward = next_td.get("reward").squeeze(-1)
                done = next_td.get("done").squeeze(-1).bool()
                
                # Store step data
                rollout_data.append({
                    "obs": obs,
                    "actions": actions,
                    "log_probs": log_probs,
                    "combined_log_prob": combined_log_prob,
                    "reward": reward,
                    "next_obs": next_obs,
                    "done": done,
                })
                
                # Update observation
                obs = next_obs
                
                # Break if done
                if done.all():
                    break
            
            # Process rollout data
            processed_data = self._process_rollout(rollout_data)
            
            # Perform PPO updates
            loss, metrics = self._ppo_update(processed_data)
            
            # Update metrics
            metrics["reward"] = processed_data["rewards"].mean().item()
            
            return {"loss": loss, **metrics}
        else:
            # Evaluation phase
            with torch.no_grad():
                # Run episode
                obs = td.get("observation")
                total_reward = 0
                
                done = False
                while not done:
                    # Sample action from policy
                    action_dict = self.policy.sample_action(obs)
                    actions = action_dict['actions']
                    
                    # Create action TensorDict
                    action_td = TensorDict({
                        "action": TensorDict({
                            "crossover_op": actions['crossover_op'],
                            "mutation_op": actions['mutation_op'],
                            "crossover_rate": actions['crossover_rate'],
                            "mutation_rate": actions['mutation_rate'],
                            "selection_method": actions['selection_method'],
                        }, batch_size=obs.shape[0:1]),
                    }, batch_size=obs.shape[0:1])
                    
                    # Step environment
                    next_td = self.env.step(action_td)
                    next_obs = next_td.get("observation")
                    reward = next_td.get("reward").squeeze(-1)
                    done = next_td.get("done").squeeze(-1).bool()
                    
                    # Update total reward
                    total_reward += reward
                    
                    # Update observation
                    obs = next_obs
                    
                    # Break if done
                    if done.all():
                        break
            
            # Get best solution from environment
            best_fitness = self.env.best_fitness.item()
            best_solution = self.env.best_individual
            
            return {
                "reward": total_reward.mean().item(),
                "best_fitness": best_fitness,
                "best_solution": best_solution,
            }
    
    def _process_rollout(self, rollout_data):
        """Process rollout data for PPO updates."""
        # Extract data
        obs = torch.cat([step["obs"] for step in rollout_data])
        actions = {
            key: torch.cat([step["actions"][key] for step in rollout_data])
            for key in rollout_data[0]["actions"]
        }
        log_probs = {
            key: torch.cat([step["log_probs"][key] for step in rollout_data])
            for key in rollout_data[0]["log_probs"]
        }
        combined_log_prob = torch.cat([step["combined_log_prob"] for step in rollout_data])
        rewards = torch.cat([step["reward"] for step in rollout_data])
        next_obs = torch.cat([step["next_obs"] for step in rollout_data])
        dones = torch.cat([step["done"] for step in rollout_data])
        
        # Compute value estimates
        with torch.no_grad():
            values = self.critic(obs).squeeze(-1)
            next_values = self.critic(next_obs).squeeze(-1)
        
        # Compute advantages using GAE
        advantages = self._compute_advantages(rewards, values, next_values, dones)
        
        return {
            "obs": obs,
            "actions": actions,
            "log_probs": log_probs,
            "combined_log_prob": combined_log_prob,
            "rewards": rewards,
            "values": values,
            "advantages": advantages,
            "returns": advantages + values,
        }
    
    def _compute_advantages(self, rewards, values, next_values, dones, gamma=0.99, lambda_=0.95):
        """Compute advantages using Generalized Advantage Estimation (GAE)."""
        # Initialize advantages
        advantages = torch.zeros_like(rewards)
        
        # Compute advantages
        gae = 0
        for t in reversed(range(len(rewards))):
            # Compute TD error
            if t == len(rewards) - 1:
                # For the last step, use next_value
                next_value = next_values[t]
            else:
                # For other steps, use the value of the next step
                next_value = values[t + 1]
            
            # Compute delta (TD error)
            delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
            
            # Compute GAE
            gae = delta + gamma * lambda_ * (1 - dones[t]) * gae
            
            # Store advantage
            advantages[t] = gae
        
        return advantages
    
    def _ppo_update(self, data):
        """Perform PPO updates."""
        # Get optimizer
        optimizer = self.optimizers()
        
        # Get data
        obs = data["obs"]
        actions = data["actions"]
        old_log_probs = data["combined_log_prob"]
        advantages = data["advantages"]
        returns = data["returns"]
        
        # Normalize advantages
        if self.ppo_cfg["normalize_adv"]:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO epochs
        for _ in range(self.ppo_cfg["ppo_epochs"]):
            # Create mini-batches
            batch_size = obs.size(0)
            mini_batch_size = min(self.ppo_cfg["mini_batch_size"], batch_size)
            
            # Shuffle indices
            indices = torch.randperm(batch_size)
            
            # Process mini-batches
            for start_idx in range(0, batch_size, mini_batch_size):
                # Get mini-batch indices
                end_idx = min(start_idx + mini_batch_size, batch_size)
                mb_indices = indices[start_idx:end_idx]
                
                # Get mini-batch data
                mb_obs = obs[mb_indices]
                mb_actions = {key: actions[key][mb_indices] for key in actions}
                mb_old_log_probs = old_log_probs[mb_indices]
                mb_advantages = advantages[mb_indices]
                mb_returns = returns[mb_indices]
                
                # Evaluate actions
                eval_result = self.policy.evaluate_actions(mb_obs, mb_actions)
                mb_new_log_probs = eval_result["combined_log_prob"]
                mb_entropy = eval_result["combined_entropy"]
                
                # Compute value loss
                mb_values = self.critic(mb_obs).squeeze(-1)
                value_loss = F.mse_loss(mb_values, mb_returns)
                
                # Compute policy loss
                ratio = torch.exp(mb_new_log_probs - mb_old_log_probs)
                surrogate1 = ratio * mb_advantages
                surrogate2 = torch.clamp(
                    ratio, 
                    1.0 - self.ppo_cfg["clip_range"], 
                    1.0 + self.ppo_cfg["clip_range"]
                ) * mb_advantages
                policy_loss = -torch.min(surrogate1, surrogate2).mean()
                
                # Compute entropy loss
                entropy_loss = -mb_entropy.mean()
                
                # Compute total loss
                loss = (
                    policy_loss 
                    + self.ppo_cfg["vf_lambda"] * value_loss 
                    - self.ppo_cfg["entropy_lambda"] * entropy_loss
                )
                
                # Optimize
                optimizer.zero_grad()
                self.manual_backward(loss)
                
                # Clip gradients
                if self.ppo_cfg["max_grad_norm"] is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.parameters(), 
                        self.ppo_cfg["max_grad_norm"]
                    )
                
                optimizer.step()
        
        # Return metrics
        metrics = {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": mb_entropy.mean().item(),
        }
        
        return loss.item(), metrics 