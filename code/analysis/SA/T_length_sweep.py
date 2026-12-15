import pandas as pd, numpy as np
from matplotlib import pyplot as plt

layout_seed = 42
budget = 5_000_000

df = pd.read_csv(f'code/data/SA/T_length_sweep/runs_LayoutSeed{layout_seed}.csv')
df = df[(df['layout_seed'] == layout_seed) & (df['num_moves'] == budget)]

g = df.groupby('T_length')['E_min'].agg(['mean', 'std', 'min', 'count'])

fig, ax1 = plt.subplots(figsize=(7, 5))

ax1.scatter(df['T_length'], df['E_min'], s=8, alpha=0.25, color='gray', label='single runs')
ax1.errorbar(g.index, g['mean'], yerr=g['std'], fmt='o-', capsize=3, label='mean ± std')
ax1.set_xscale('log')
ax1.set_xlabel('Temperature length')
ax1.set_ylabel('Shortest path length')
ax1.legend()

plt.tight_layout(); plt.show()