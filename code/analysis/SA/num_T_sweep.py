import pandas as pd, numpy as np
from matplotlib import pyplot as plt

layout_seed = 42

df = pd.read_csv(f'code/data/SA/num_T_sweep/runs_LayoutSeed{layout_seed}.csv')
df = df[(df['layout_seed'] == layout_seed) & (df['T_length'] == 9900)]

g = df.groupby('num_moves')['E_min'].agg(['mean', 'std', 'min', 'count'])

fig, ax1 = plt.subplots(figsize=(7, 5))

ax1.scatter(df['num_moves'], df['E_min'], s=8, alpha=0.25, color='gray', label='single runs')
ax1.errorbar(g.index, g['mean'], yerr=g['std'], fmt='o-', capsize=3, label='mean ± std')
# ax1.plot(g.index, g['min'], 'k--', label='best of runs')
ax1.set_xscale('log')
ax1.set_xlabel('Total number of moves')
ax1.set_ylabel('Shortest path length')
ax1.legend()

plt.tight_layout(); plt.show()