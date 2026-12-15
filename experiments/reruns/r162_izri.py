"""Re-run of Izri, Groz & Maniu (corpus #162) under the thesis protocol.
Their code and bundled data; their intended tuned parameters (dict_params.json,
which main.py fails to load because json.load is given a file name);
30 common seeds instead of 20; adds B0 Random and B5 Greedy (LinUCB with
scale 0); paired Wilcoxon + Holm within each dataset.
Usage: python r162_izri.py DATASET NSEEDS T OUT.json"""
import sys, os, ast, json, time
import numpy as np
REPO = os.path.abspath(sys.argv[5] if len(sys.argv) > 5 else '.')
os.chdir(REPO); sys.path.insert(0, REPO)
from algorithms.LinearBandits import *
from algorithms.models import *
from data.load_data import *
ds, nseeds, T, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
P = ast.literal_eval(open('dict_params.json').read())[ds]
P['Greedy'] = dict(P['LinUCB']); P['Greedy']['scale'] = 0.0
models = {'CBSCFD': CBSCFD, 'SOFUL_2m': SOFUL_2m, 'CBRAP': CBRAP, 'ConfidenceBall1_FJLT': ConfidenceBall1_FJLT,
          'LinUCB': LinUCB, 'Random': Random, 'Greedy': LinUCB}
# ConfidenceBall1 omitted: about 140 s per 100 rounds on MNIST, beyond the compute available; it is a baseline, not part of the tested claim
with_init = ['Movielens', 'Steam', 'Amazon', 'Yahoo']
dfs = load_dataset(name=ds, init=True) if ds in with_init else None
res = {m: [] for m in models}; t0 = time.time()
if os.path.exists(out):
    res.update(json.load(open(out))['final_regret'])
for s in range(len(res['Random']), nseeds):
    if ds in with_init:
        theta, A, nA, d = load_dataset(df_data=dfs, name=ds, seed=s)
    else:
        theta, A, nA, d = load_dataset(name=ds, seed=12) if ds != 'MNIST' else load_dataset(name=ds)
    opt = Optimal(theta, action_set=A, seed=s); opt.run(T, time_limit=40000); rmax = opt.cumulative_reward
    for name, M in models.items():
        reps = 5 if name in ('CBRAP', 'ConfidenceBall1_FJLT') else 1
        regs = []
        for j in range(reps):
            kw = dict(P.get(name, {'scale': 0, 'lam': 0}))
            if name in ('CBRAP', 'ConfidenceBall1_FJLT'): kw['seed_proj'] = j
            m = M(theta, action_set=A, sigma=0.1, seed=s, delta=1 / T, **kw); m.run(T, time_limit=40000)
            regs.append(float((rmax - m.cumulative_reward)[-1]))
        res[name].append(float(np.mean(regs)))
    json.dump(dict(dataset=ds, T=T, nseeds=nseeds, d=int(d), n_actions=int(nA), final_regret=res), open(out, 'w'))
    print(ds, 'seed', s, round(time.time() - t0), {k: round(v[-1], 2) for k, v in res.items()}, flush=True)
json.dump(dict(dataset=ds, T=T, nseeds=nseeds, d=int(d), n_actions=int(nA), final_regret=res), open(out, 'w'))
