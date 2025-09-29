# COLA Implementation Guide for RL4CO

This document provides step-by-step instructions for implementing the Circle of Life Algorithm (COLA) in the RL4CO framework.

---

## 1. Overview
COLA is an adaptive metaheuristic for optimization, inspired by the cyclical nature of exploration and exploitation. It is especially suited for population-based algorithms like Genetic Algorithms (GA) and problems such as the Traveling Salesperson Problem (TSP).

---

## 2. Prerequisites
- Python 3
- RL4CO repository (this workspace)
- Familiarity with population-based optimization and RL4CO's GAControllerEnv

---

## 3. Implementation Steps

### Step 1: Review Existing GA Environment
- Study `rl4co/envs/ga/controller.py` and `GAControllerEnv`.
- Note how population, fitness, diversity, and operators are managed.

### Step 2: Define COLA States and Parameters
- **Hard Days (Exploration):** High mutation rate, low crossover rate.
- **Easy Days (Exploitation):** Low mutation rate, high crossover rate.
- Track metrics: fitness improvement (`ΔF`), population diversity (`D`).

### Step 3: Implement State Transition Logic
- Start in Hard Days.
- Switch to Easy Days if `ΔF` exceeds a threshold.
- Return to Hard Days if `ΔF` drops and `D` is low (premature convergence).
- Add logic to periodically re-inject diversity.

### Step 4: Integrate COLA into GAControllerEnv
- Add a COLA controller class or function.
- At each generation, evaluate metrics and update GA parameters according to COLA state.
- Log state transitions and parameter changes for analysis.

### Step 5: Test on TSP
- Use RL4CO's TSP environments (e.g., `TSPEnv`).
- Run experiments to verify COLA's adaptive behavior and ability to escape local optima.

### Step 6: Document and Visualize Results
- Record performance, state transitions, and diversity over time.
- Visualize the cyclical pattern and compare with standard GA.

---

## 4. Tips
- Use RL4CO's logging and visualization tools.
- Modularize COLA logic for easy experimentation.
- Tune thresholds for state transitions based on problem size and difficulty.

---

## 5. References
- See `rl4co/envs/ga/controller.py` for GA implementation details.
- Refer to the COLA concept document for theoretical background.

---

**Contact:** For questions, reach out to the RL4CO maintainers or Gemini AI.
