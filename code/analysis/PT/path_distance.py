import numpy as np, pandas as pd
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection

run_id = 'LayoutSeed42_PTSeed1042_numReplicas10_CitiesPerReplica100_Tmin0.0015_Tmax0.015_numSwap25300_SwapLength100'
traj = pd.read_csv(f'code/new_PT_data/traj/{run_id}.csv')

def plot_path(ax, cities, title):
    '''Plots closed path though all cities'''
    path = np.append(cities, cities[:1], axis=0)    # closed path through all cities
    ax.plot(path[:, 0], path[:, 1], 'o-')
    ax.set_title(f'{title}')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_aspect('equal')

with np.load(f'code/new_PT_data/tours/{run_id}.npz') as df:
    fig, axs = plt.subplots(1, 2)
    plot_path(axs[0], df['replicas_init'][0], 'Initial')
    plot_path(axs[1], df['cities_min'], 'Best')
plt.show()

df = np.load(f'code/new_PT_data/tours/{run_id}.npz')
n, acc, Ts = df['swap_trials'], df['swap_acc'], df['Ts']
M = len(Ts)

rounds = traj['round'].to_numpy()
E = traj[[f'E_T{i}' for i in range(M)]].to_numpy()      # E[sample, rung]
rec_freq = rounds[1] - rounds[0]

# replay the swaps: label[rung] = which replica sits at that rung
label = np.arange(M)
rep_rung = np.empty((len(rounds), M), dtype=int)         # rung of each replica at each sample
j = 0
for r in range(len(n)):
    if acc[r]:
        label[n[r]], label[n[r]+1] = label[n[r]+1], label[n[r]]
    if (r + 1) % rec_freq == 0 and j < len(rounds):
        rep_rung[j, label] = np.arange(M)
        j += 1

E_rep = np.take_along_axis(E, rep_rung, axis=1)          # energy of each replica
T_rep = Ts[rep_rung]                                     # temperature of each replica

fig, ax = plt.subplots(figsize=(10, 6))
cmap = plt.get_cmap('coolwarm', M)                         # M discrete colours, blue (cold) -> red (hot)
norm = plt.matplotlib.colors.BoundaryNorm(np.arange(M + 1) - 0.5, M)
# for k in range(10):
for k in [7, 8, 9]:
    pts = np.column_stack((rounds, E_rep[:, k])).reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap=cmap, norm=norm, linewidth=1)
    lc.set_array(rep_rung[:-1, k])                         # rung index, not temperature
    ax.add_collection(lc)
ax.set_xlim(rounds.min(), rounds.max())
ax.set_ylim(E_rep.min(), E_rep.max())
ax.set_ylim(9, 12)
ax.set_xlabel('Round'); ax.set_ylabel('Energy')
cb = fig.colorbar(lc, ax=ax, label='Temperature', ticks=np.arange(M))
cb.set_ticklabels([f'{T:.4g}' for T in Ts])
plt.tight_layout(); plt.show()