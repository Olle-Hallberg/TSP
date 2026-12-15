import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection

run_id = 'LayoutSeed42_SASeed1042_numCities100_numT253_T00.15_TLength100000_CR0.99'
traj = pd.read_csv(f'code/new_SA_data/traj/{run_id}.csv')

def plot_path(ax, cities, title):
    '''Plots closed path though all cities'''
    path = np.append(cities, cities[:1], axis=0)    # closed path through all cities
    ax.plot(path[:, 0], path[:, 1], 'o-')
    ax.set_title(f'{title}')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_aspect('equal')

with np.load(f'code/new_SA_data/tours/{run_id}.npz') as df:
    fig, axs = plt.subplots(1, 2)
    plot_path(axs[0], df['cities_init'], 'Initial')
    plot_path(axs[1], df['cities_min'], 'Best')
plt.show()

# LineCollection draft: color each line segment by the mean temperature of its two endpoint rows.
xy = np.column_stack((traj['step'], traj['E']))
segments = np.stack((xy[:-1], xy[1:]), axis=1)
segment_temperatures = (traj['T'].to_numpy()[:-1] + traj['T'].to_numpy()[1:]) / 2

fig, ax = plt.subplots()
line = LineCollection(segments, cmap='coolwarm')
line.set_array(segment_temperatures)
ax.add_collection(line)
ax.autoscale()
ax.set_xlabel('Step')
ax.set_ylabel('Distance')
fig.colorbar(line, ax=ax, label='Temperature')
plt.show()