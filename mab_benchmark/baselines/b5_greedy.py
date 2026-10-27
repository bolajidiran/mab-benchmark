"""
B5: Greedy (pure exploitation)
==============================

Pull every arm once, in index order, then always pull the arm with the
highest empirical mean reward (ties broken uniformly at random). This is
epsilon-greedy with epsilon = 0, the "Greedy" reference of the KuaiRec test
(Chapter Four) and the context-free counterpart of the greedy linear model
(`mab_benchmark.algorithms.Lin`) of Pires et al. (2025).

Role in benchmark
-----------------
Mandatory from release 1.4.0. It tests whether an algorithm's exploration
buys anything: Pires et al. (2025) found that a purely greedy linear model
matched or beat exploratory contextual bandits on 89% of the datasets of a
large offline comparison, so a claim of superiority that omits a greedy
reference cannot show that exploration, rather than exploitation, earned it.
In the contextual setting S4 the greedy linear model `Lin` is run as well.
"""

from __future__ import annotations
import numpy as np
from mab_benchmark.core import BanditAlgorithm


class Greedy(BanditAlgorithm):
    """Baseline B5: pure exploitation after one pull of every arm."""

    def __init__(self, n_arms: int, context_dim: int = 0) -> None:
        super().__init__(n_arms, context_dim)

    def reset(self) -> None:
        self.counts = np.zeros(self.n_arms, dtype=int)
        self.estimates = np.zeros(self.n_arms, dtype=float)

    def choose_arm(self, t: int, context: np.ndarray | None = None) -> int:
        untried = np.flatnonzero(self.counts == 0)
        if untried.size:
            return int(untried[0])
        best = np.flatnonzero(self.estimates == self.estimates.max())
        return int(best[0]) if best.size == 1 else int(np.random.choice(best))

    def update(self, arm: int, reward: float, t: int, context: np.ndarray | None = None) -> None:
        self.counts[arm] += 1
        self.estimates[arm] += (reward - self.estimates[arm]) / self.counts[arm]

    def __repr__(self) -> str:
        return f"Greedy(n_arms={self.n_arms})"
