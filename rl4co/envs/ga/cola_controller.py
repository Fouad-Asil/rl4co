"""
COLAController: Implements the Circle of Life Algorithm (COLA) for adaptive metaheuristic control in GAControllerEnv.
"""
import torch

class COLAController:
    def __init__(self, delta_f_threshold=0.01, diversity_threshold=0.1, reinject_period=10):
        self.state = "hard"  # Start in Hard Days
        self.delta_f_threshold = delta_f_threshold
        self.diversity_threshold = diversity_threshold
        self.reinject_period = reinject_period
        self.generation = 0
        self.last_best_fitness = None
        self.last_diversity = None
        self.log = []

    def update(self, best_fitness, diversity):
        delta_f = 0.0 if self.last_best_fitness is None else best_fitness - self.last_best_fitness
        self.last_best_fitness = best_fitness
        self.last_diversity = diversity
        self.generation += 1

        # State transition logic
        if self.state == "hard":
            if delta_f > self.delta_f_threshold:
                self.state = "easy"
        elif self.state == "easy":
            if delta_f < self.delta_f_threshold and diversity < self.diversity_threshold:
                self.state = "hard"

        # Periodic diversity reinjection
        reinject = (self.generation % self.reinject_period == 0)
        self.log.append({
            "generation": self.generation,
            "state": self.state,
            "delta_f": delta_f,
            "diversity": diversity,
            "reinject": reinject
        })
        return self.state, reinject

    def get_params(self):
        if self.state == "hard":
            return {"mutation_rate": 0.3, "crossover_rate": 0.5}
        else:
            return {"mutation_rate": 0.05, "crossover_rate": 0.9}

    def get_log(self):
        return self.log

if __name__ == "__main__":
    cola = COLAController(delta_f_threshold=0.05, diversity_threshold=0.2, reinject_period=3)
    # Simulate a sequence of best fitness and diversity values
    fitness_seq = [0.1, 0.15, 0.22, 0.23, 0.25, 0.24, 0.26, 0.27, 0.28, 0.29]
    diversity_seq = [0.3, 0.28, 0.25, 0.22, 0.21, 0.19, 0.18, 0.17, 0.16, 0.15]
    for f, d in zip(fitness_seq, diversity_seq):
        state, reinject = cola.update(f, d)
        params = cola.get_params()
        print(f"Gen {cola.generation}: State={state}, Reinjected={reinject}, Params={params}, Fitness={f}, Diversity={d}")
    print("\nCOLA Log:")
    for entry in cola.get_log():
        print(entry)
