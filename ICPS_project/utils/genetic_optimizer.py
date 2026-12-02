import random
import numpy as np


class GeneticOptimizer:
    """
    Genetic algorithm for optimizing pipeline selection.
    """

    def __init__(self, population_size=20, generations=10, mutation_rate=0.1, seed=None):
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def optimize(self, space, num_parts, objective_func):
        """
        Optimize a pipeline using genetic algorithm.

        Args:
            space: List or sequence of possible algorithm names
            num_parts: Number of parts in the pipeline
            objective_func: Function to evaluate a pipeline

        Returns:
            list: Best pipeline (list of algorithm names)
        """
        space_list = list(space)
        if not space_list:
            raise ValueError("Search space cannot be empty.")
        if num_parts <= 0:
            raise ValueError("num_parts must be greater than 0.")
        if self.population_size <= 0:
            raise ValueError("population_size must be greater than 0.")

        population = [
            np.random.choice(space_list, num_parts).tolist()
            for _ in range(self.population_size)
        ]

        best_individual = population[0].copy()
        best_score = float('-inf')

        for _ in range(max(1, self.generations)):
            scores = [float(objective_func(ind)) for ind in population]

            gen_best_idx = int(np.argmax(scores))
            if scores[gen_best_idx] > best_score:
                best_score = scores[gen_best_idx]
                best_individual = population[gen_best_idx].copy()

            selected = []
            for _ in range(self.population_size):
                idx1 = random.randint(0, self.population_size - 1)
                idx2 = random.randint(0, self.population_size - 1)
                winner = idx1 if scores[idx1] >= scores[idx2] else idx2
                selected.append(population[winner].copy())

            new_population = []
            for i in range(0, self.population_size, 2):
                if i + 1 < self.population_size:
                    parent1 = selected[i]
                    parent2 = selected[i + 1]
                    if num_parts > 1:
                        crossover_point = random.randint(1, num_parts - 1)
                        child1 = parent1[:crossover_point] + parent2[crossover_point:]
                        child2 = parent2[:crossover_point] + parent1[crossover_point:]
                    else:
                        child1 = parent1.copy()
                        child2 = parent2.copy()
                    new_population.extend([child1, child2])
                else:
                    new_population.append(selected[i].copy())

            for individual in new_population:
                if random.random() < self.mutation_rate:
                    idx = random.randint(0, num_parts - 1)
                    individual[idx] = random.choice(space_list)

            population = new_population

        # Final evaluation on last generation
        final_scores = [float(objective_func(ind)) for ind in population]
        last_best_idx = int(np.argmax(final_scores))
        if final_scores[last_best_idx] > best_score:
            best_individual = population[last_best_idx].copy()

        return best_individual