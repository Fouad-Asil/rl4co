import torch
from cola_controller import COLAController
from rl4co.envs.routing.tsp.generator import TSPGenerator
from rl4co.utils.ops import get_tour_length

def run_cola_on_rl4co_tsp(num_generations=20, population_size=10, tsp_size=20):
    generator = TSPGenerator(num_loc=tsp_size)
    td = generator._generate([population_size])
    locs = td["locs"]  # shape: [population_size, tsp_size, 2]
    cola = COLAController(delta_f_threshold=0.05, diversity_threshold=0.2, reinject_period=5)
    # Each individual is a permutation of tsp_size
    population = [torch.randperm(tsp_size) for _ in range(population_size)]
    for gen in range(num_generations):
        # Compute fitness: negative tour length (maximize fitness = minimize length)
        ordered_locs = torch.stack([locs[i][population[i]] for i in range(population_size)])
        fitness = -get_tour_length(ordered_locs)
        diversity = population_diversity(population)
        best_fitness = fitness.max().item()
        state, reinject = cola.update(best_fitness, diversity)
        params = cola.get_params()
        print(f"Gen {cola.generation}: State={state}, Reinjected={reinject}, Params={params}, BestFitness={best_fitness:.4f}, Diversity={diversity:.4f}")
        # Diversity reinjection
        if reinject:
            for i in range(population_size // 5):
                population[i] = torch.randperm(tsp_size)
        # Simulate mutation
        for i in range(population_size):
            if torch.rand(1).item() < params["mutation_rate"]:
                idx = torch.randint(0, tsp_size, (2,))
                population[i][idx[0]], population[i][idx[1]] = population[i][idx[1]], population[i][idx[0]]
    print("\nCOLA Log:")
    for entry in cola.get_log():
        print(entry)

def population_diversity(population):
    pop_size = len(population)
    if pop_size < 2:
        return 0.0
    total = 0
    count = 0
    for i in range(pop_size):
        for j in range(i+1, pop_size):
            total += (population[i] != population[j]).float().mean().item()
            count += 1
    return total / count if count > 0 else 0.0

if __name__ == "__main__":
    run_cola_on_rl4co_tsp()
