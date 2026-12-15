import pandas as pd, numpy as np
from matplotlib import pyplot as plt

df = pd.read_csv('code/data/SA/hist/runs_LayoutSeed42.csv')

table = df.groupby('layout_seed').agg(
    mean=('E_min', 'mean'), std=('E_min', 'std'), best=('E_min', 'min'),
    n=('E_min', 'count'), moves=('num_moves', 'mean'), time=('runtime', 'mean'))
table['std/mean'] = table['std']/table['mean']
# print(table)

layouts = sorted(df['layout_seed'].unique())
fig, axes = plt.subplots(1, len(layouts), figsize=(5*len(layouts), 4), squeeze=False)
for ax, ls in zip(axes[0], layouts):
    d = df.loc[df['layout_seed'] == ls, 'E_min']
    ax.hist(d, bins=25)
    ax.axvline(d.mean(), color='k', linestyle='--', label='mean')
    # ax.set_title(f'Layout {ls}')
    ax.set_xlabel('Shortest path length')
axes[0, 0].set_ylabel('Number of runs')
axes[0, 0].legend()
plt.tight_layout(); plt.show()