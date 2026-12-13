"""Genetic optimizer with elitism, ported from the earlier demo."""

from __future__ import annotations

import random

import numpy as np


class GeneticOptimizer:
    def __init__(self, pop_size: int = 120, chromosome_length: int = 40, seed: int = 42):
        self.pop_size = pop_size
        self.chromosome_length = chromosome_length
        self.rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)
        self.population = np_rng.integers(0, 2, (pop_size, chromosome_length)).astype(np.float32)

    def fitness_function(self, chromosome: np.ndarray) -> float:
        score = float(np.sum(chromosome))
        if np.all(chromosome[10:20] == 1):
            score += 50
        return score

    def evolve(self, generations: int = 40) -> list[float]:
        history: list[float] = []
        for _ in range(generations):
            fitnesses = np.array([self.fitness_function(ind) for ind in self.population])
            history.append(float(np.max(fitnesses)))
            elite = self.population[int(np.argmax(fitnesses))].copy()

            probs = fitnesses - fitnesses.min() + 1e-6
            probs = probs / probs.sum()
            selected = np.random.choice(self.pop_size, self.pop_size, p=probs)
            parents = self.population[selected]

            children = []
            for i in range(0, self.pop_size, 2):
                p1 = parents[i]
                p2 = parents[(i + 1) % self.pop_size]
                point = self.rng.randint(1, self.chromosome_length - 1)
                child1 = np.concatenate((p1[:point], p2[point:]))
                child2 = np.concatenate((p2[:point], p1[point:]))
                for child in (child1, child2):
                    for j in range(self.chromosome_length):
                        if self.rng.random() < 0.04:
                            child[j] = 1 - child[j]
                children.extend([child1, child2])

            self.population = np.asarray(children[: self.pop_size], dtype=np.float32)
            self.population[0] = elite
        return history
