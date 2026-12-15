"""Protocol verdicts for the re-run published comparisons (paired Wilcoxon, Holm, alpha 0.05)."""
import json, glob, os, itertools
import numpy as np
from scipy import stats

R = os.environ.get('MAB_RERUN_RESULTS', os.path.join(os.path.abspath(os.path.dirname(__file__)), 'results'))
OUT = {}


def holm(pairs_p, alpha=0.05):
    order = sorted(pairs_p, key=lambda k: pairs_p[k]); m = len(order); sig = {}; stop = False
    for j, k in enumerate(order):
        s = (not stop) and pairs_p[k] <= alpha / (m - j); stop = stop or not s; sig[k] = s
    return sig


def pairwise(res, higher_better):
    names = sorted(res); P = {}
    for a, b in itertools.combinations(names, 2):
        x, y = np.asarray(res[a]), np.asarray(res[b])
        P[(a, b)] = 1.0 if np.allclose(x, y) else float(stats.wilcoxon(x, y).pvalue)
    S = holm(P); V = {}
    for (a, b), p in P.items():
        ma, mb = np.mean(res[a]), np.mean(res[b])
        better = a if ((ma > mb) == higher_better) else b
        V[(a, b)] = V[(b, a)] = dict(p=p, sig=S[(a, b)], winner=better if S[(a, b)] else None)
    return V


def judge(V, claim_winner, claim_loser):
    v = V[(claim_winner, claim_loser)]
    if not v['sig']:
        return 'not significant', v['p']
    return ('confirmed' if v['winner'] == claim_winner else 'reversed'), v['p']


# ---- Pires et al. (2025), ML-100k, NDCG@20
runs = sorted(glob.glob(os.path.join(R, 'pires_runs', 'seed_*.json')))
if runs:
    res = {}
    for f in runs:
        for k, v in json.load(open(f)).items():
            res.setdefault(k, []).append(v)
    V = pairwise(res, True)
    claims = [(e, 'Lin') for e in ('LinUCB', 'LinGreedy', 'LinTS')]
    OUT['pires2025_ml100k'] = dict(n=len(runs), means={k: float(np.mean(v)) for k, v in res.items()},
                                   sd={k: float(np.std(v, ddof=1)) for k, v in res.items()},
                                   published={'Lin': 0.039, 'LinUCB': 0.04013, 'LinGreedy': 0.03958, 'LinTS': 0.04021},
                                   claims=[dict(claim=f'{a} > {b}', verdict=judge(V, a, b)[0], p=judge(V, a, b)[1]) for a, b in claims],
                                   share_seeds_claim_holds={a: float(np.mean(np.array(res[a]) > np.array(res['Lin']))) for a, _ in claims})

# ---- Izri et al. (2026): sketching beats random projection on regret
iz = {}
for f in sorted(glob.glob(os.path.join(R, 'izri_runs', '*.json'))):
    d = json.load(open(f)); res = d['final_regret']; n = min(len(v) for v in res.values())
    if n < 2:
        continue
    res = {k: v[:n] for k, v in res.items()}
    V = pairwise(res, False)
    cl = []
    for a in ('CBSCFD', 'SOFUL_2m'):
        for b in ('CBRAP', 'ConfidenceBall1_FJLT'):
            vv, p = judge(V, a, b); cl.append(dict(claim=f'{a} < {b} (regret)', verdict=vv, p=p))
    base = []
    for a in ('CBSCFD', 'SOFUL_2m', 'CBRAP', 'ConfidenceBall1_FJLT', 'LinUCB'):
        for b in ('Random', 'Greedy'):
            vv, p = judge(V, a, b); base.append(dict(claim=f'{a} < {b}', verdict=vv, p=p))
    iz[d['dataset']] = dict(n=n, means={k: float(np.mean(v)) for k, v in res.items()}, claims=cl, baselines=base)
if iz:
    OUT['izri2026'] = iz

# ---- Jeunen (2025): IPS-family estimates unbiased with analytic TS propensities
js = sorted(glob.glob(os.path.join(R, 'jeunen_runs', 'seed_*.json')))
if js:
    rows = [json.load(open(f)) for f in js]
    est = {}
    for name in rows[0]['estimators']:
        err = np.array([r['estimators'][name]['estimate'] - r['truth'] for r in rows])
        hw = np.array([r['estimators'][name]['half_width_2567'] for r in rows])
        p = float(stats.wilcoxon(err).pvalue) if len(err) > 5 else None
        est[name] = dict(mean_error=float(err.mean()), sd_error=float(err.std(ddof=1)), p_wilcoxon=p,
                         coverage_2567=float(np.mean(np.abs(err) <= hw)), rel_bias=float(np.mean(err / np.array([r['truth'] for r in rows]))))
    ps = {k: v['p_wilcoxon'] for k, v in est.items() if v['p_wilcoxon'] is not None}
    S = holm(ps) if ps else {}
    for k in est:
        est[k]['bias_significant_holm'] = bool(S.get(k, False))
    OUT['jeunen2025'] = dict(n=len(rows), N=rows[0]['N'], G=rows[0]['G'], estimators=est)

json.dump(OUT, open(os.path.join(R, 'rerun_verdicts.json'), 'w'), indent=1, default=str)
print(json.dumps(OUT, indent=1, default=str)[:4000])
