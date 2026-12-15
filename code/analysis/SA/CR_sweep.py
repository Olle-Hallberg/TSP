import pandas as pd, numpy as np
from matplotlib import pyplot as plt

df = pd.read_csv('SA_CR_sweep_data/runs_LayoutSeed43.csv')

g = df.groupby('CR')['E_min'].agg(['mean', 'std', 'count'])

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(g.index, g['std']/g['mean'], 'o-')
ax.set_xlabel('Cooling factor')
ax.set_ylabel('std/mean of shortest path length')
plt.tight_layout(); plt.show()