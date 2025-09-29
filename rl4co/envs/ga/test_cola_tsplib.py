import torch
import numpy as np
from cola_controller import COLAController

def load_tsplib_coords(filename):
    coords = []
    with open(filename, 'r') as f:
        in_section = False
        for line in f:
            if line.startswith("NODE_COORD_SECTION"):
                in_section = True
                continue
            if in_section:
                if line.strip() == "EOF":
                    break
                parts = line.strip().split()
                if len(parts) >= 3:
                    coords.append([float(parts[1]), float(parts[2])])
    return np.array(coords)

def tour_length(tour, coords):
    length = 0.0
    for i in range(len(tour)):
        a, b = tour[i], tour[(i+1) % len(tour)]
        length += np.linalg.norm(coords[a] - coords[b])
    return length

def population_fitness(population, coords):
    # Lower tour length is better, so fitness = -length
    return torch.tensor([-tour_length(tour.tolist(), coords) for tour in population])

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

def run_cola_on_tsplib(tsplib_file, num_generations=20, population_size=10):
    coords = load_tsplib_coords(tsplib_file)
    tsp_size = len(coords)
    cola = COLAController(delta_f_threshold=0.05, diversity_threshold=0.2, reinject_period=5)
    population = [torch.randperm(tsp_size) for _ in range(population_size)]
    for gen in range(num_generations):
        fitness = population_fitness(population, coords)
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

if __name__ == "__main__":
    # Example usage: replace 'berlin52.tsp' with your TSPLIB file path
    run_cola_on_tsplib("berlin52.tsp")
