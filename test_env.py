import torch
from rl4co.envs import CVRPEnv

# Create environment
env = CVRPEnv(generator_params={"num_loc": 20, "capacity": 30})
print("Environment created successfully")

# Generate a test instance
td = env.reset(batch_size=[1])
print(f"Test instance generated with keys: {td.keys()}")

# Print some information about the environment
print(f"Number of locations: {td['locs'].shape[-2]}")
print(f"Capacity: {td['capacity']}")
print(f"Initial action mask shape: {td['action_mask'].shape}")

# Take a few random actions
print("\nTaking a few random actions:")
for i in range(5):
    # Get valid actions
    valid_actions = torch.where(td["action_mask"][0])[0]
    if len(valid_actions) == 0:
        print(f"Step {i+1}: No valid actions available")
        break
        
    # Choose a random valid action
    action_idx = torch.randint(len(valid_actions), (1,)).item()
    action = valid_actions[action_idx].unsqueeze(0)
    print(f"Step {i+1}: Taking action {action.item()}")
    
    # Take the action
    next_td = env.step(td.clone().set("action", action))["next"]
    
    # Print some information
    print(f"  Current node: {next_td['current_node'].item()}")
    print(f"  Used capacity: {next_td['used_capacity'].item()}")
    print(f"  Done: {next_td['done'].item()}")
    
    # Update td for next step
    td = next_td

# Test generating multiple solutions
print("\nGenerating multiple random solutions:")
num_solutions = 3
solutions = []

for i in range(num_solutions):
    current_td = env.reset(batch_size=[1])
    actions = []
    
    while not current_td["done"].all():
        # Get valid actions
        valid_actions = torch.where(current_td["action_mask"][0])[0]
        
        # Choose a random valid action
        action_idx = torch.randint(len(valid_actions), (1,)).item()
        action = valid_actions[action_idx].unsqueeze(0)
        actions.append(action)
        
        # Take the action
        current_td = env.step(current_td.clone().set("action", action))["next"]
    
    solution = torch.cat(actions)
    solutions.append(solution)
    print(f"Solution {i+1}: {solution.tolist()}")

# Stack solutions and get rewards
solutions = torch.stack(solutions)
rewards = env.get_reward(env.reset(batch_size=[num_solutions]), solutions)

print("\nRewards:")
for i, reward in enumerate(rewards):
    print(f"Solution {i+1}: {reward.item()}")

# Find the best solution
best_idx = rewards.argmax()
print(f"\nBest solution: {solutions[best_idx].tolist()}")
print(f"Best reward: {rewards[best_idx].item()}") 