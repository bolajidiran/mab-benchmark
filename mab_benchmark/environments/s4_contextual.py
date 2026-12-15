"""
S4: Contextual Bandit — Open Bandit Dataset Replayer and Synthetic Setting
==========================================================================

Source: BenchmarkSpec_Vermorel2005.docx, Gap E-5; GAP5 Pillar 4;
        TwoTierProtocol_GAP5.docx, Pillar 2; Li et al. (2011);
        Saito et al. (2020), the Open Bandit Dataset (OBD).

What it is
----------
Each round the algorithm must choose which fashion item (arm) of the
ZOZOTOWN catalogue to recommend.  The reward is a binary click signal.
In the synthetic variant each round also carries a feature vector (user
context), and the same arm may be good for one context and bad for another.

Two variants
------------
OBDReplayer               — replays the real Open Bandit Dataset log
                            (data/obd_clean/, released with the repository
                            under CC BY 4.0): Tier 2 of S4.
SyntheticContextualBandit — a synthetic linear-logistic contextual bandit
                            (fully reproducible, no data required): Tier 1.

The bias-free Tier 1 calibrated on the OBD item click-through rates is
OBDCalibratedBandit (s4_obd_sim.py); the KuaiRec environment is
KuaiRecBandit (s4_kuairec.py).

Replayer method (Li et al., 2011)
----------------------------------
The replayer accepts only rounds where the logged arm matches the
algorithm's chosen arm, which gives an unbiased CTR estimate when the log
was collected by a known policy.  The uniform-random OBD log needs no
correction; the Bernoulli Thompson sampling log is replayed with rejection
sampling, accept_prob_t = min(1, c / pscore_t) with c = 1/K, the rule of
obd_preprocessing/step5_run_s4_replay.py.  Every replay-based Tier 2
result must also report the replay-bias diagnostics of mab_benchmark.replay
(burst_profile, shuffle_within_windows, matched_ratios, replay_integrity).

Parameters
----------
K = 80 (OBD items)
r_t in {0, 1}  (click / no click)
"""

from __future__ import annotations
from pathlib import Path
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_OBD_DIRS = (_ROOT / "data" / "obd_clean", _ROOT / "obd_preprocessing" / "cache")


# ==========================================================================
# Open Bandit Dataset Replayer (Tier 2 of S4)
# ==========================================================================

class OBDReplayer:
    """
    Offline replayer evaluation on the Open Bandit Dataset (Saito et al., 2020).

    Reads the cleaned log written by obd_preprocessing (clean_random.npz or
    clean_bts.npz: one row per impression, with the item shown, the click,
    the slate position and the logging policy's propensity score).  The
    cleaned logs ship with the repository in data/obd_clean/; the raw
    dataset and its documentation are at https://github.com/st-tech/zr-obp.

    Parameters
    ----------
    log : {"random", "bts"}
        Which behaviour policy's log to replay.  "random" (uniform
        logging, 1,374,165 rows) is the S4 Tier 2 log; "bts" (Bernoulli
        Thompson sampling) is replayed with rejection sampling.
    data_dir : str | Path | None
        Folder holding clean_<log>.npz; by default data/obd_clean/, then
        obd_preprocessing/cache/.
    position : int | None
        Replay only impressions at this slate position (1, 2 or 3);
        None pools the three positions, as the thesis does.
    start, stop : int | None
        Row range of the log to replay (rows are in time order).

    Usage
    -----
    >>> replayer = OBDReplayer(log="random")
    >>> alg = ThompsonSampling(n_arms=replayer.n_arms)
    >>> result = replayer.run(alg)
    >>> print(result["ctr"], result["n_accepted"])
    """

    VALID_LOGS = ("random", "bts")

    def __init__(
        self,
        log: str = "random",
        data_dir: str | Path | None = None,
        position: int | None = None,
        start: int | None = None,
        stop: int | None = None,
    ) -> None:
        if log not in self.VALID_LOGS:
            raise ValueError(f"log must be one of {self.VALID_LOGS}, got {log!r}.")
        dirs = (Path(data_dir),) if data_dir is not None else _OBD_DIRS
        path = next((d / f"clean_{log}.npz" for d in dirs if (d / f"clean_{log}.npz").exists()), None)
        if path is None:
            raise FileNotFoundError(
                f"clean_{log}.npz not found in {[str(d) for d in dirs]}.\n"
                "Clone the repository with its data/ folder, or rebuild the "
                "cleaned logs with obd_preprocessing/prepare.py.  "
                "SyntheticContextualBandit needs no data."
            )
        r = np.load(path)
        keep = slice(start, stop)
        item = r["item"][keep].astype(int)
        click = r["click"][keep].astype(float)
        pscore = r["pscore"][keep].astype(float)
        if position is not None:
            m = r["pos"][keep] == position
            item, click, pscore = item[m], click[m], pscore[m]
        self.log = log
        self.data_path = path
        self.arms = item
        self.rewards = click
        self.pscore = pscore
        self.n_arms = int(r["item"].max()) + 1
        self.n_rows = int(item.size)
        self.logged_ctr = float(click.mean()) if click.size else float("nan")

    def accept_prob(self) -> np.ndarray | None:
        """Rejection-sampling acceptance probabilities: None for the uniform
        log, min(1, c / pscore_t) with c = 1/K for the bts log (the
        ACCEPT_FLOOR of obd_preprocessing)."""
        if self.log == "random":
            return None
        return np.minimum(1.0, (1.0 / self.n_arms) / self.pscore)

    def run(self, algorithm: "BanditAlgorithm", seed: int = 0) -> dict:
        """
        Run one replayer pass over the log.

        The algorithm must already be initialised with n_arms=self.n_arms.
        For each logged row the algorithm chooses an arm; if it matches the
        logged item, the event is accepted and the algorithm updates on the
        logged click.  The algorithm's clock is its number of accepted
        events + 1.

        Returns
        -------
        dict with keys:
            cumulative_reward : float   (clicks on accepted events)
            n_accepted        : int
            ctr               : float   (cumulative_reward / n_accepted)
            logged_ctr        : float   (CTR of the replayed log rows)
        """
        from mab_benchmark.replay import replay as _replay   # needs scipy
        out = _replay(algorithm, self.arms, self.rewards,
                      accept_prob=self.accept_prob(),
                      rng=np.random.default_rng(seed))
        return {
            "cumulative_reward": float(out["clicks"]),
            "n_accepted":        int(out["accepted"]),
            "ctr":               float(out["ctr"]),
            "logged_ctr":        self.logged_ctr,
        }

    def __repr__(self) -> str:
        return (
            f"OBDReplayer(log={self.log!r}, n_arms={self.n_arms}, "
            f"n_rows={self.n_rows})"
        )


# ==========================================================================
# Synthetic Contextual Bandit (Tier 1 of S4)
# ==========================================================================

class SyntheticContextualBandit:
    """
    Synthetic linear contextual bandit: the fully reproducible Tier 1 of S4.

    Its real-data counterparts are the Open Bandit Dataset replay
    (OBDReplayer, Tier 2) and OBDCalibratedBandit (Tier 1 on OBD item CTRs).
    Results from this environment are labelled 'S4_SYNTHETIC' in
    leaderboard submissions.

    Model
    -----
    Each arm a has a hidden parameter theta_a in R^d.
    At round t, context x_t ~ N(0, I_d).
    Expected reward: mu_a(x_t) = sigmoid(x_t @ theta_a).
    Observed reward: r_t ~ Bernoulli(mu_a(x_t)).

    Parameters
    ----------
    K            : int   — number of arms (default 50)
    T            : int   — time horizon (10_000 or 50_000)
    context_dim  : int   — dimension of context vector (default 10)
    seed         : int   — random seed
    """

    VALID_T = {10_000, 50_000}

    def __init__(
        self,
        K: int = 50,
        T: int = 10_000,
        context_dim: int = 10,
        seed: int = 0,
    ) -> None:
        if T not in self.VALID_T:
            raise ValueError(f"S4 requires T in {self.VALID_T}, got {T}.")

        self.K           = K
        self.T           = T
        self.context_dim = context_dim
        self.seed        = seed
        self.n_arms      = K

        rng = np.random.default_rng(seed)
        # Each arm has a d-dimensional weight vector
        self.thetas = rng.normal(0.0, 0.5, size=(K, context_dim))
        # Pre-generate all contexts for reproducibility
        self._contexts = rng.normal(0.0, 1.0, size=(T, context_dim))
        self._t = 0

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))

    def reset(self) -> None:
        self._t = 0

    def context(self, t: int) -> np.ndarray:
        """Return the context vector for round t (1-indexed)."""
        return self._contexts[t - 1]

    def expected_reward(self, arm: int, context: np.ndarray) -> float:
        return float(self._sigmoid(context @ self.thetas[arm]))

    def pull(self, arm: int, rng_or_t, rng: np.random.Generator | None = None) -> float:
        # Accept both pull(arm, rng) and pull(arm, t, rng) signatures.
        # In the two-argument form the internal clock advances on every
        # call, so round k uses context k.
        if rng is None:
            rng = rng_or_t
            self._t += 1
            t = self._t
        else:
            t = int(rng_or_t)
            self._t = t
        ctx = self.context(t)
        mu  = self.expected_reward(arm, ctx)
        return float(rng.uniform() < mu)

    def mu_star(self, t: int) -> float:
        ctx = self.context(t)
        return max(self.expected_reward(a, ctx) for a in range(self.K))

    def expected_random_regret(self) -> float:
        """Expected cumulative regret of the uniform Random policy on this
        instance's pre-drawn contexts: sum_t (max_a mu_a(x_t) - mean_a mu_a(x_t))."""
        mu = self._sigmoid(self._contexts @ self.thetas.T)       # (T, K)
        return float((mu.max(axis=1) - mu.mean(axis=1)).sum())

    def regret_increment(self, arm: int, t: int) -> float:
        ctx = self.context(t)
        return self.mu_star(t) - self.expected_reward(arm, ctx)

    def __repr__(self) -> str:
        return (
            f"SyntheticContextualBandit(K={self.K}, T={self.T}, "
            f"context_dim={self.context_dim}, seed={self.seed})"
        )
