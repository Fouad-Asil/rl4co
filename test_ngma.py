import torch
from tensordict import TensorDict
from rl4co.envs import CVRPEnv
from rl4co.models.zoo.am import AttentionModel
from rl4co.models.zoo.ngma import NGMA

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Create environment
env = CVRPEnv(generator_params={"num_loc": 20, "capacity": 30})
print("Environment created successfully")

# Generate a test instance
td = env.reset(batch_size=[1])
print(f"Test instance generated with keys: {td.keys()}")

# Create and train a small AM model
am_model = AttentionModel(env=env).to(device)
print("AM model created successfully")

# Move test instance to device
td = td.to(device)

# Test the AM model directly
print("Testing AM model directly...")
try:
    with torch.no_grad():
        # Get embeddings
        embeddings, _ = am_model.policy.encoder(td)
        
        # Reset environment
        current_td = env.reset(batch_size=[1]).to(device)
        
        # Decode greedily
        actions = []
        while not current_td["done"].all():
            logits = am_model.policy(current_td, embeddings)
            action = logits.argmax(-1)
            actions.append(action)
            current_td = env.step(current_td.clone().set("action", action))["next"]
        
        solution = torch.cat(actions)
        reward = env.get_reward(td, solution.unsqueeze(0))
        
        print(f"AM solution found with reward: {reward.item()}")
        print(f"AM solution: {solution.tolist()}")
except Exception as e:
    print(f"Error testing AM model: {e}")
    import traceback
    traceback.print_exc()

# Create a minimal version of NGMA
print("\nCreating minimal NGMA implementation...")

class SimpleNGMA:
    def __init__(self, env, policy, population_size=10):
        self.env = env
        self.policy = policy
        self.population_size = population_size
        self.encoder = policy.encoder
    
    def solve(self, td):
        # Generate multiple solutions with different starting points
        solutions = []
        rewards = []
        
        with torch.no_grad():
            # Get embeddings
            embeddings, _ = self.encoder(td)
            
            # Generate solutions
            for i in range(self.population_size):
                # Reset environment
                current_td = self.env.reset(batch_size=[1]).to(td.device)
                
                # Decode greedily
                actions = []
                while not current_td["done"].all():
                    logits = self.policy(current_td, embeddings)
                    action = logits.argmax(-1)
                    actions.append(action)
                    current_td = self.env.step(current_td.clone().set("action", action))["next"]
                
                solution = torch.cat(actions)
                solutions.append(solution)
            
            # Stack solutions and get rewards
            solutions = torch.stack(solutions)
            rewards = self.env.get_reward(td.repeat(self.population_size, 1), solutions)
            
            # Return the best solution
            best_idx = rewards.argmax()
            return solutions[best_idx], rewards[best_idx]

# Create and run the simple NGMA
simple_ngma = SimpleNGMA(env, am_model.policy, population_size=5)
print("Simple NGMA created successfully")

print("Solving with simple NGMA...")
try:
    solution, reward = simple_ngma.solve(td)
    print(f"Simple NGMA solution found with reward: {reward.item()}")
    print(f"Simple NGMA solution: {solution.tolist()}")
except Exception as e:
    print(f"Error with simple NGMA: {e}")
    import traceback
    traceback.print_exc() 