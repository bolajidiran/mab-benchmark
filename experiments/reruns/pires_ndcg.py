"""NDCG@20 on the full test set from Pires et al. saved recommendations, using their metric code."""
import sys, os, glob, ast, json
root = os.path.abspath(sys.argv[1]); sys.path.insert(0, root); os.chdir(root)
import pandas as pd, numpy as np, src
from src.metrics.ndcg import ndcg
out = {}
for alg in ['Lin', 'LinUCB', 'LinGreedy', 'LinTS']:
    f = sorted(glob.glob(f'2-experiments/ml-100k/incremental/{alg}/als/item_mean/*/final_recommendations.csv'))[-1]
    df = pd.read_csv(f, sep=src.DELIMITER)
    df[src.COLUMN_RECOMMENDATIONS] = df[src.COLUMN_RECOMMENDATIONS].apply(lambda s: np.array(ast.literal_eval(s))[:20])
    out[alg] = float(ndcg(df))
print(json.dumps(out))
