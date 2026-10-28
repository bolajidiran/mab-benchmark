"""Re-run of Jeunen (2025), Counterfactual Inference under Thompson Sampling (corpus #4),
under the thesis protocol. Their released, modified OBP; their synthetic design
(A = 10 actions, d = 10, beta = -1.5, logistic sparse reward, 2,048 training rounds,
LogisticTS target with analytic propensities). The published validation uses one
dataset seed (random_state = 0); here each seed draws a new environment, training
log, target policy and test log. Test size reduced from 1e6 to N (compute) and the
ground truth from 5e5 to G Monte Carlo rows.
Usage: python r004_jeunen.py SEED N G OUT.json"""
import sys, os, json, time
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'third_party', 'ope-ts-recsys-2025'))
sys.path.insert(0, REPO)
import numpy as np
from obp.dataset import SyntheticBanditDataset, logistic_sparse_reward_function
from obp.policy import LogisticTS
from obp.ope import (OffPolicyEvaluation, InverseProbabilityWeighting,
                     SelfNormalizedInverseProbabilityWeighting, InverseProbabilityWeightingOptimalBaseline)

seed, N, G, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
t0 = time.time()
A, d, train_N = 10, 10, 2048
ds = SyntheticBanditDataset(n_actions=A, dim_context=d, beta=-1.5, reward_type="binary",
                            reward_function=logistic_sparse_reward_function, random_state=seed)
tr = ds.obtain_batch_bandit_feedback(n_rounds=train_N)
pol = LogisticTS(dim=d, n_actions=A, batch_size=train_N, alpha_=1.0, lambda_=1e-3, random_state=seed)
for a, r, x in zip(tr["action"], tr["reward"], tr["context"]):
    pol.update_params(action=a, reward=r, context=x)
te = ds.obtain_batch_bandit_feedback(n_rounds=N)
dist = pol.predict(context=te["context"], monte_carlo=False)
dist /= dist.sum(axis=1, keepdims=True)
ope = OffPolicyEvaluation(bandit_feedback=te, ope_estimators=[InverseProbabilityWeighting(),
                          SelfNormalizedInverseProbabilityWeighting(), InverseProbabilityWeightingOptimalBaseline()])
est = {}
for name, e in ope.ope_estimators_.items():
    inp = ope._create_estimator_inputs(action_dist=dist)[name]
    mu = float(e.estimate_policy_value(**inp)); var = float(e.estimate_variance(**inp))
    half99 = 2.567 * np.sqrt(var / N) if name != 'snipw' else 2.567 * np.sqrt(var)
    est[name] = dict(estimate=mu, half_width_2567=float(half99))
gt = ds.obtain_batch_bandit_feedback(n_rounds=G)
truth = float(ds.calc_ground_truth_policy_value(expected_reward=gt["expected_reward"],
              action_dist=pol.predict(context=gt["context"], monte_carlo=True)))
json.dump(dict(seed=seed, N=N, G=G, truth=truth, logging_value=float(np.mean(gt["reward"])), estimators=est,
               seconds=round(time.time() - t0)), open(out, 'w'))
print(seed, round(truth, 4), {k: round(v['estimate'], 4) for k, v in est.items()}, round(time.time() - t0), flush=True)
