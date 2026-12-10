import numpy as np
import pandas as pd
from typing import Optional, Tuple, List, Callable

class OptProblem:
    def __init__(self, dim: int, lb: np.ndarray, ub: np.ndarray, objective_func: Callable):
        self.dim = dim
        self.lb = lb.copy()
        self.ub = ub.copy()
        self._objective = objective_func
    
    def objective(self, x: np.ndarray) -> float:
        return self._objective(x)

def latin_hypercube_sampling(n: int, dim: int, lb: np.ndarray, ub: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Generate Latin Hypercube Samples"""
    samples = np.zeros((n, dim))
    for i in range(dim):
        perm = rng.permutation(n)
        samples[:, i] = lb[i] + (perm + rng.random(n)) * (ub[i] - lb[i]) / n
    return samples


class LSRTDE:
    def __init__(self):
        # Problem info
        self.problem = None

        # Bounds
        self.ub = None
        self.lb = None
        self.dim = 0

        # Random number generator
        self.rng = None

        # Population info
        self.PS = 0             # init PS (overall)
        self.PS_new = 0         # current size of populationNew
        self.PS_top = 0         # current size of populationTop
        self.PS_min = 0         # min size of populationTop
        self.PS_max = 0         # max size of populationTop
        self.PS_updated = 0     # new pop size value (before reduction)

        # Populations
        self.populationTop = None
        self.fitnessTop = None
        self.populationNew = None
        self.fitnessNew = None
        self.populationTemp = None
        self.fitnessTemp = None

        # Best solution
        self.bestSolution = None
        self.bestFitness = float('inf')

        # Trial solution
        self.trial = None

        # Parameters
        self.SR = None  # Success Rate
        self.F = None   # Difference multiplier
        self.Cr = None  # Crossover rate

        # Parameters adaptation
        self.memorySize = 5
        self.memoryFilled = 0
        self.memoryIter = 0
        self.memoryCr = None
        self.tempSuccessCr = None

        self.deltaF = None      # fitness difference (for Lehmer mean)
        self.weightsL = None    # weights (for Lehmer mean)

        # Indices
        self.indicesTop = None
        self.indicesNew = None

        # Logs
        self.generation = 0
        self.eval = 0
        self.max_eval = 0

        self.eval_lsr = None
        self.max_eval_lsr = None

        self.everyIter = 0
        self.evals_start_value = 0
        self.logs_evals = None
        self.logs_bestFitness = None


    def objective(self, x: np.ndarray) -> float:
        self.eval += 1
        self.eval_lsr += 1
        return self.problem.objective(x)


    # rng functions
    def discrete_distribution(self, weights: np.ndarray) -> int:
        """Return random integer based on weights"""
        return self.rng.choice(len(weights), p = weights / np.sum(weights))


    def initialize(self, reset = True):
        """Initialize the algorithm"""
        self.dim = self.problem.dim
        self.lb = self.problem.lb.copy()
        self.ub = self.problem.ub.copy()

        self.generation = 0
        self.eval = 0
        if reset:
          self.memoryFilled = 0
          self.memoryIter = 0
          self.SR = 0.5

        # Initialize populations
        self.populationTop = latin_hypercube_sampling(self.PS, self.dim, self.lb, self.ub, self.rng)
        self.fitnessTop = np.full(self.PS, float('inf'))
        self.populationNew = np.zeros((self.PS_new, self.dim))
        self.fitnessNew = np.full(self.PS_new, float('inf'))
        self.populationTemp = np.zeros((self.PS, self.dim))
        self.fitnessTemp = np.full(self.PS, float('inf'))
        self.trial = np.zeros(self.dim)

        # Initialize arrays
        self.indicesTop = np.arange(self.PS)
        self.indicesNew = np.arange(self.PS)

        if reset:
          self.weightsL = np.zeros(self.PS)
          self.tempSuccessCr = np.zeros(self.PS)
          self.deltaF = np.zeros(self.PS)
          self.memoryCr = np.ones(self.memorySize)

        # Initialize logs
        self.logs_evals = []
        self.logs_bestFitness = []

    def update_memory_cr(self):
      """Update Cr memory"""
      if self.memoryFilled > 0:
          new_cr = 0.5 * (self.mean_wl(self.tempSuccessCr[:self.memoryFilled],
                                      self.deltaF[:self.memoryFilled]) +
                          self.memoryCr[self.memoryIter])
          self.memoryCr[self.memoryIter] = new_cr
          self.memoryIter = (self.memoryIter + 1) % self.memorySize

    def mean_wl(self, improv: np.ndarray, temp_weights: np.ndarray) -> float:
        """Weighted Lehmer mean"""
        if len(improv) == 0:
            return 1.0

        sum_weight = np.sum(temp_weights)
        if abs(sum_weight) < 1e-8:
            return 1.0

        # Update weights
        self.weightsL[:len(improv)] = temp_weights / sum_weight

        # Calculate Lehmer mean
        numerator = np.sum(self.weightsL[:len(improv)] * improv * improv)
        denominator = np.sum(self.weightsL[:len(improv)] * improv)

        if abs(denominator) > 1e-8:
            return numerator / denominator
        else:
            return 1.0

    def linear_size_reduction(self):
        """Linear population size reduction"""
        points_to_remove = self.PS_new - self.PS_updated

        for _ in range(points_to_remove):
            # Find worst solution
            worst_idx = np.argmax(self.fitnessNew[:self.PS_new])

            # Remove worst solution
            if worst_idx < self.PS_new - 1:
                self.populationNew[worst_idx:self.PS_new-1] = self.populationNew[worst_idx+1:self.PS_new].copy()
                self.fitnessNew[worst_idx:self.PS_new-1] = self.fitnessNew[worst_idx+1:self.PS_new].copy()

            self.PS_new -= 1

    def optimize(self,
                 problem,
                 rng: np.random.Generator,
                 max_eval: int,
                 pop_size_min: int,
                 pop_size_max: int,
                 every_iter: int,
                 do_reduction: bool = True,
                 initial_population = None,
                 initial_fitness = None,
                 reset = True,
                 evals_start_value = 0):

        """Main optimization routine"""
        self.problem = problem
        self.rng = rng
        self.max_eval = max_eval
        self.PS_min = pop_size_min
        self.PS_max = pop_size_max
        self.PS_top = pop_size_max
        self.PS_new = pop_size_max
        self.PS = pop_size_max * 2
        self.everyIter = every_iter
        self.evals_start_value = evals_start_value
        if self.eval_lsr is None:
            self.eval_lsr = 0
        if self.max_eval_lsr is None:
            self.max_eval_lsr = self.max_eval

        self.initialize(reset)

        # Evaluate initial population
        if not (initial_population is None):
            self.populationTop = np.zeros((self.PS, self.dim))
            self.fitnessTop = np.full(self.PS, float('inf'))
            self.populationTop[:self.PS_top] = initial_population.copy() #
            self.bestSolution = self.populationTop[np.argmin(self.fitnessTop)].copy()
            
        if not (initial_fitness is None):
            self.fitnessTop[:self.PS_top] = initial_fitness.copy()
            self.fitnessTemp = self.fitnessTop
            self.bestFitness = np.min(self.fitnessTop)
            for ind in range(self.PS_new):
                self.indicesTop[ind] = ind
        else:
          for ind in range(self.PS_new):
              self.fitnessTop[ind] = self.objective(self.populationTop[ind])
              self.fitnessTemp[ind] = self.fitnessTop[ind]
              self.indicesTop[ind] = ind

              if self.fitnessTop[ind] < self.bestFitness:
                  self.bestFitness = self.fitnessTop[ind]
                  self.bestSolution = self.populationTop[ind].copy()

              if self.eval % 250 == 0:
                  self.logs_update()

        # Sort initial population
        if not np.allclose(self.fitnessTemp[:self.PS_new], self.fitnessTemp[0]):
            sorted_indices = np.argsort(self.fitnessTemp[:self.PS_new])
            self.indicesTop[:self.PS_new] = sorted_indices

        # Initialize populationNew with sorted populationTop
        for i in range(self.PS_new):
            self.populationNew[i] = self.populationTop[self.indicesTop[i]].copy()
            self.fitnessNew[i] = self.fitnessTemp[self.indicesTop[i]]

        PFIndex = 0

        # Main optimization loop
        while self.eval < self.max_eval:
            meanF = 0.4 + np.tanh(self.SR * 5) * 0.25
            sigmaF = 0.02

            # Sort populations
            if not np.allclose(self.fitnessTop[:self.PS_new], self.fitnessTop[0]):
                self.indicesTop[:self.PS_new] = np.argsort(self.fitnessTop[:self.PS_new])

            if not np.allclose(self.fitnessNew[:self.PS_new], self.fitnessNew[0]):
                self.indicesNew[:self.PS_new] = np.argsort(self.fitnessNew[:self.PS_new])

            # Calculate weights for selection
            fitTemp2 = np.exp(-np.arange(self.PS_new) / self.PS_new * 3)
            p = max(2, int(self.PS_new * 0.7 * np.exp(-self.SR * 7)))

            # Process each individual
            for ind in range(self.PS_new):
                # Select base vector
                r0 = self.rng.integers(0, self.PS_new)

                # Select other vectors
                prand = self.indicesTop[self.rng.integers(0, p)]

                r1 = self.indicesNew[self.discrete_distribution(fitTemp2)]
                while r1 == ind or r1 == r0:
                    r1 = self.indicesNew[self.discrete_distribution(fitTemp2)]

                r2 = self.indicesTop[self.rng.integers(0, self.PS_new)]
                while r2 == prand:
                    r2 = self.indicesTop[self.rng.integers(0, self.PS_new)]

                # Generate F and Cr
                while True:
                    F = self.rng.normal(meanF, sigmaF)
                    if 0.0 <= F <= 1.0:
                        break

                memory_iter = self.rng.integers(0, self.memorySize)
                Cr = np.clip(self.rng.normal(self.memoryCr[memory_iter], 0.05), 0.0, 1.0)

                actualCr = 0
                crosDim = self.rng.integers(0, self.dim)  # which one surely will be crossovered

                # Mutation and crossover
                self.trial = self.populationNew[r0].copy()
                for j in range(self.dim):
                    if self.rng.random() < Cr or j == crosDim:
                        self.trial[j] = (self.populationNew[r0][j] +
                                        F * (self.populationTop[prand][j] - self.populationNew[ind][j]) +
                                        F * (self.populationNew[r1][j] - self.populationTop[r2][j]))

                        # Uniform boundary handling 
                        if self.trial[j] < self.lb[j]:
                            self.trial[j] = self.rng.uniform(self.lb[j], self.ub[j])
                        elif self.trial[j] > self.ub[j]:
                            self.trial[j] = self.rng.uniform(self.lb[j], self.ub[j])

                        actualCr += 1

                actualCr /= self.dim
                trialFitness = self.objective(self.trial)

                # Selection
                if trialFitness < self.fitnessNew[r0]:
                    improvement = self.fitnessNew[r0] - trialFitness
                    self.populationTop[self.PS_top + self.memoryFilled] = self.trial.copy()
                    self.fitnessTop[self.PS_top + self.memoryFilled] = trialFitness

                    self.populationNew[PFIndex] = self.trial.copy()
                    self.fitnessNew[PFIndex] = trialFitness

                    if trialFitness < self.bestFitness:
                        self.bestFitness = trialFitness
                        self.bestSolution = self.trial.copy()

                    self.tempSuccessCr[self.memoryFilled] = actualCr
                    self.deltaF[self.memoryFilled] = improvement
                    self.memoryFilled += 1

                    PFIndex = (PFIndex + 1) % self.PS_new

                if self.eval % 250 == 0:
                    self.logs_update()

                # Print progress
                if self.eval % self.everyIter == 0:
                    print(f"Generation: {self.generation}")
                    print(f"FEs: {self.eval} ({self.eval + self.evals_start_value})")
                    print(f"Best fitness: {self.bestFitness}")
                    if self.eval + self.evals_start_value == 61400:
                        1

                if self.eval >= self.max_eval:
                    break

            # Update success rate
            self.SR = self.memoryFilled / self.PS_new

            # Population size reduction
            if do_reduction:
                self.PS_updated = int((self.PS_min - self.PS_max) / self.max_eval_lsr * self.eval_lsr + self.PS_max)
                if self.PS_updated < self.PS_new:
                    self.linear_size_reduction()

            # Update memory
            self.update_memory_cr()
            self.PS_top = self.PS_new + self.memoryFilled
            self.memoryFilled = 0

            # Truncate populationTop if necessary
            if self.PS_top > self.PS_new:
                sorted_indices = np.argsort(self.fitnessTop[:self.PS_top])
                self.populationTop[:self.PS_new] = self.populationTop[sorted_indices[:self.PS_new]].copy()
                self.fitnessTop[:self.PS_new] = self.fitnessTop[sorted_indices[:self.PS_new]].copy()
                self.PS_top = self.PS_new

            self.generation += 1
        
    def logs_update(self):
      self.logs_evals.append(self.evals_start_value + self.eval)
      self.logs_bestFitness.append(self.bestFitness)

    def get_results(self):
        sorted_indices = np.argsort(self.fitnessTop)
        pop_res = self.populationTop[sorted_indices]
        fitness_res = self.fitnessTop[sorted_indices]

        return {
            'bestSolution': self.bestSolution,
            'bestFitness': self.bestFitness,
            'population': pop_res[:self.PS_top],
            'fitness': fitness_res[:self.PS_top],
            'logsEvals': self.logs_evals.copy(),
            'logsBestFitness': self.logs_bestFitness.copy()
        }
  
def sphere(x):
    return np.sum((x-4)**2)

def rastrigin(x):
    return np.sum((x-0.63)**2 - 10 * np.cos(2 * np.pi * (x-0.63))) + 10 * len(x)

def rosenbrock(x: np.ndarray) -> float:
    return np.sum(100.0 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)

if __name__ == "__main__":
    # Пример
    rng = np.random.default_rng(42)
    
    # Создание проблемы оптимизации
    dim = 20
    lb = np.array([-5.12] * dim)
    ub = np.array([5.12] * dim)
    problem = OptProblem(dim, lb, ub, rastrigin)

    # Запуск оптимизатора
    optimizer = LSRTDE()
    optimizer.optimize(
        problem=problem,
        rng=rng,
        max_eval=1000,
        pop_size_min=4,
        pop_size_max=200,
        every_iter=200,
        do_reduction=True,
        initial_population = None,
        initial_fitness = None
    )
