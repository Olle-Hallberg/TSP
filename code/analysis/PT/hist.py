import pandas as pd, numpy as np
from matplotlib import pyplot as plt

df = pd.read_csv('code/data/PT/hist/runs_LayoutSeed42.csv')

keys = ['layout_seed', 'T_min', 'T_max']
table = df.groupby(keys).agg(
    mean=('E_min', 'mean'), std=('E_min', 'std'), best=('E_min', 'min'),
    n=('E_min', 'count'), swap_ratio=('swap_ratio', 'mean'),
    moves=('num_moves', 'mean'), time=('runtime', 'mean'))
table['std/mean'] = table['std']/table['mean']
# print(table)

groups = list(df.groupby(keys))
fig, axes = plt.subplots(1, len(groups), figsize=(5*len(groups), 4), squeeze=False)
for ax, (key, d) in zip(axes[0], groups):
    ax.hist(d['E_min'], bins=25)
    ax.axvline(d['E_min'].mean(), color='k', linestyle='--', label='mean')
    ax.set_xlabel('Shortest path length')
axes[0, 0].set_ylabel('Number of runs')
axes[0, 0].legend()
plt.tight_layout(); plt.show()