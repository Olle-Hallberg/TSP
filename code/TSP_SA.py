#   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -

import numpy as np
from numpy import random
from math import sqrt
from itertools import permutations
from matplotlib import pyplot as plt
import os, csv
# os.environ['NUMBA_BOUNDSCHECK'] = '1'
from numba import njit
import time

#   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -

@njit
def dist(cities, n0, n1):
    '''Computes the distence between two cities'''
    d = sqrt((cities[n0, 0] - cities[n1, 0])**2 + (cities[n0, 1] - cities[n1, 1])**2)   # sqrt(Δx^2 + Δy^2)
    return d

@njit
def H(cities):
    '''Computes the path lenth through all cities'''
    d = 0
    for i in range(len(cities)-1):
        d += dist(cities, i, i+1)    # distance between all cities
    d += dist(cities, -1, 0)         # distance between last and first city
    return d

@njit
def city_swap(cities):
    '''Computes energy difference when the order of two randomly chosen cities are swapped'''
    N = len(cities)
    n0 = random.randint(0, N)       # randomly choose two cities
    n1 = random.randint(0, N)
    while n0 == n1:                 # redraw if equal
        n1 = random.randint(0, N)
    d = abs(n0 - n1)
    if d == 1 or d == N - 1:                                    # if they are neighbours or the first and last city of the tour
        if (d == 1 and n0 > n1) or (d == N - 1 and n0 < n1):    # make shure n0 is visited first
            first = n0
            last = n1
            n0 = last
            n1 = first
        E0 = 0                                                  # compute length of the old path through:
        E0 += dist(cities, (n0-1)%N, n0)                        # city before n0 to n0
        E0 += dist(cities, n0, n1)                              # n0 to n1
        E0 += dist(cities, n1, (n1+1)%N)                        # n1 to city after n1
        E1 = 0                                                  # compute length of the new path through:
        E1 += dist(cities, (n0-1)%N, n1)                        # city before n0 to n1
        E1 += dist(cities, n1, n0)                              # n1 to n0
        E1 += dist(cities, n0, (n1+1)%N)                        # n0 to city after n1
    else:
        E0 = 0                                                          # compute length of the old path through:
        E0 += dist(cities, (n0-1)%N, n0) + dist(cities, n0, (n0+1)%N)   # city before n0 to n0, n0 to city after n0
        E0 += dist(cities, (n1-1)%N, n1) + dist(cities, n1, (n1+1)%N)   # city before n1 to n1, n1 to city after n1
        E1 = 0                                                          # compute length of the new path through:
        E1 += dist(cities, (n0-1)%N, n1) + dist(cities, n1, (n0+1)%N)   # city before n0 to n1, n1 to city after n0
        E1 += dist(cities, (n1-1)%N, n0) + dist(cities, n0, (n1+1)%N)   # city before n1 to n0, n0 to city after n1
    dE = E1 - E0
    return dE, n0, n1

@njit
def SA(cities, num_T: int, T_length: int, T0, CR, SA_seed: int, rec_freq: int):
    '''Performs simulated annealing'''
    random.seed(SA_seed)
    cities = np.copy(cities)
    cities_min = np.copy(cities)
    T = T0
    T_rec = np.empty(num_T)
    E = H(cities)
    E_min = E
    E_rec = np.empty((num_T*T_length)//rec_freq)
    err_max = 0.0
    step = 0
    j = 0
    for i in range(num_T):
        T_rec[i] = T
        for _ in range(T_length):
            # propose a switch in the order two randomly chosen cities are visited
            dE, n0, n1 = city_swap(cities)
            # accept or reject by a Metropolis algorithm
            if dE <= 0 or np.exp(-dE/T) > random.rand():
                E += dE
                x0 = cities[n0, 0]
                y0 = cities[n0, 1]
                cities[n0, 0] = cities[n1, 0]
                cities[n0, 1] = cities[n1, 1]
                cities[n1, 0] = x0
                cities[n1, 1] = y0
                if E < E_min:
                    E_min = E
                    cities_min[:, :] = cities 
            step += 1
            if step % rec_freq == 0:
                E_rec[j] = E
                j += 1
        T *= CR
        # print('T =', T, 'distance =', E)
        err = abs(E - H(cities))
        if err > err_max:
            err_max = err
    return cities, E, cities_min, E_min, E_rec, T_rec, err_max

def record_run(params, res, runs_csv='new_SA_data/runs.csv'):
    '''Writes CSV with SA data'''
    os.makedirs(os.path.dirname(runs_csv) or '.', exist_ok=True)
    row = {**params, **res}
    new = not os.path.exists(runs_csv)
    if not new:
        with open(runs_csv) as f:
            header = f.readline().strip().split(',')
        if header != list(row.keys()):
            raise ValueError(f'Columns differ from {runs_csv}: start a new file')
    with open(runs_csv, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)

class TSP:
    def __init__(self, num_cities, layout_seed):
        '''Initialize cities with random position'''
        self.layout_seed = layout_seed
        random.seed(layout_seed)
        self.cities = random.rand(num_cities, 2)

    def plot_path(self, cities):
        '''Plots closed path though all cities'''
        path = np.append(cities, cities[:1], axis=0)    # closed path through all cities
        dist = H(cities)
        plt.plot(path[:,0], path[:,1], 'o-') 
        plt.title(f'Path though cities\n Path length: {dist}')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.show()

    def run(self, num_T, T_length, T0, CR, SA_seed, rec_freq=1000, record='none', out_dir='new_SA_data'):
        '''Runs SA. Record: 'none' = nothing is written, 'runs' = one row in runs.csv, 'full' = one row in runs.csv + traj/<run_id>.csv'''
        # record: 'none' = nothing is written
        #         'runs' = one row in runs.csv
        #         'full' = one row in runs.csv + traj/<run_id>.csv
        if record not in ('none', 'runs', 'full'):
            raise ValueError("record must be 'none', 'runs' or 'full'")
        num_T, T_length, SA_seed, rec_freq = int(num_T), int(T_length), int(SA_seed), int(rec_freq)
        T0, CR = float(T0), float(CR)
        if record != 'full':
            rec_freq = num_T*T_length   # E_rec then holds a single value, no big array

        t0 = time.perf_counter()
        cities_final, E_final, cities_min, E_min, E_rec, T_rec, err_max = SA(self.cities, num_T, T_length, T0, CR, SA_seed, rec_freq)
        t = time.perf_counter() - t0

        num_cities = len(self.cities)
        run_id = f'LayoutSeed{self.layout_seed}_SASeed{SA_seed}_numCities{num_cities}_numT{num_T}_T0{T0:.4g}_TLength{T_length}_CR{CR}'

        if record in ('runs', 'full'):
            params = dict(run_id=run_id, layout_seed=self.layout_seed, SA_seed=SA_seed, num_cities=num_cities, num_T=num_T, T_length=T_length, T0=T0, CR=CR, rec_freq=rec_freq if record == 'full' else 0)
            res = dict(E_init=H(self.cities), E_final=E_final, E_min=E_min, T_final=T_rec[-1], num_moves=len(T_rec)*T_length, E_err_max=err_max, runtime=t)
            record_run(params, res, f'{out_dir}/runs.csv')

        if record == 'full':
            os.makedirs(f'{out_dir}/traj', exist_ok=True)
            steps = rec_freq*np.arange(1, len(E_rec) + 1)
            T_col = T_rec[(steps - 1)//T_length]
            np.savetxt(f'{out_dir}/traj/{run_id}.csv', np.column_stack((steps, T_col, E_rec)), delimiter=',', header='step,T,E', comments='', fmt=('%d', '%.17g', '%.17g'))
            os.makedirs(f'{out_dir}/tours', exist_ok=True)
            np.savez_compressed(f'{out_dir}/tours/{run_id}.npz', cities_init=self.cities, cities_final=cities_final, cities_min=cities_min)
        return cities_final, cities_min

    def brute_force(self):
        '''Computes the shortest path by brute force'''
        shortest_tour = None
        shortest_distance = float('inf')
        for order in permutations(range(len(self.cities))): # for every possible ordering of the cities
            tour = self.cities[list(order)]                 # arrange the cities in the current order
            distance = H(tour)                              # compute current path length
            if distance < shortest_distance:                # update shortest path length and its configuration
                shortest_distance = distance
                shortest_tour = tour
        return shortest_tour, shortest_distance

#   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -

if __name__ == '__main__':
    seed = 42

    num_cities = 100
    T_length = 100_000
    T0 = 1.5/np.sqrt(num_cities)
    CR = 0.99
    num_T = int(np.ceil(1 + np.log(0.012/T0)/np.log(CR)))

    TS = TSP(num_cities, seed)
    TS.plot_path(TS.cities)

    # warm-up: compiles the Numba functions (nothing is recorded)
    TS.run(1000, 100, T0, CR, seed+1, record='none')

    # T_num sweep
    # T_length = num_cities*(num_cities-1)
    # num_T_list = [1, 10, 50, 100, 500, 1000]
    # for SA_seed in range(1000, 1100):
    #     for num_T in num_T_list:
    #         TS.run(num_T, T_length, T0, CR, SA_seed, record='runs')

    # T_length sweep
    # budget = 5_000_000
    # T_length_list = [1000, 5000, 10_000, 50_000, 100_000, 500_000]
    # for SA_seed in range(1000, 1100):
    #     for T_length in T_length_list:
    #         num_T = budget//T_length
    #         TS.run(num_T, T_length, T0, CR, SA_seed, record='runs')

    # CR sweep
    # T_length = 100_000
    # T_target = 0.012
    # CR_list = [0.90, 0.92, 0.94, 0.96, 0.98]
    # for CR in CR_list:
    #     num_T = int(np.ceil(1 + np.log(T_target/T0)/np.log(CR)))
    #     for SA_seed in range(1000, 1100):
    #         TS.run(num_T, T_length, T0, CR, SA_seed, record='runs')

    # record = 'none' | 'runs' | 'full'
    cities_final, cities_min = TS.run(num_T, T_length, T0, CR, seed+1000, rec_freq=1000, record='full')
    TS.plot_path(cities_min)

    # shortest_tour, shortest_distance = TS.brute_force()
    # print(shortest_distance)

#   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -