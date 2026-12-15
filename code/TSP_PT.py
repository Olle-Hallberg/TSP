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
    n0 = random.randint(0, N)
    n1 = random.randint(0, N)
    while n0 == n1:
        n1 = random.randint(0, N)
    d = abs(n0 - n1)
    if d == 1 or d == N - 1:
        if (d == 1 and n0 > n1) or (d == N - 1 and n0 < n1):
            first = n0
            last = n1
            n0 = last
            n1 = first
        E0 = 0
        E0 += dist(cities, (n0-1)%N, n0)
        E0 += dist(cities, n0, n1)
        E0 += dist(cities, n1, (n1+1)%N)
        E1 = 0
        E1 += dist(cities, (n0-1)%N, n1)
        E1 += dist(cities, n1, n0)
        E1 += dist(cities, n0, (n1+1)%N)
    else:      
        E0 = 0
        E0 += dist(cities, (n0-1)%N, n0) + dist(cities, n0, (n0+1)%N)
        E0 += dist(cities, (n1-1)%N, n1) + dist(cities, n1, (n1+1)%N)
        E1 = 0
        E1 += dist(cities, (n0-1)%N, n1) + dist(cities, n1, (n0+1)%N)
        E1 += dist(cities, (n1-1)%N, n0) + dist(cities, n0, (n1+1)%N)
    dE = E1 - E0
    return dE, n0, n1

@njit
def replica_swap(replicas, Ts, Es):
    '''Computes energy and beta difference when the configuration of two randomly chosen replicas are swapped'''
    n = random.randint(0, len(replicas)-1)
    dBeta = 1/Ts[n] - 1/Ts[n+1]
    dE = Es[n] - Es[n+1]
    return dBeta, dE, n

@njit
def PT(replicas, T_min, T_max, num_swap: int, swap_length: int, PT_seed: int, rec_freq: int):
    '''Performs parallel tempering'''
    random.seed(PT_seed)
    M = len(replicas)
    replicas = np.copy(replicas)
    cities_min = np.copy(replicas[0])
    Ts = np.linspace(T_min, T_max, M)
    Es = np.array([H(replicas[i]) for i in range(M)])
    E_min = Es[0]
    Es_rec = np.empty((num_swap//rec_freq, M))
    min_i = 0
    swap_trial_rec = np.empty(num_swap, dtype=np.int64)
    swap_acc_rec = np.zeros(num_swap, dtype=np.int8)
    err_max = 0.0
    j = 0
    for s in range(num_swap):
        for i in range(M):
            # Metropolis method
            for _ in range(swap_length):
                # propose a switch in the order two randomly chosen cities are visited
                dE, n0, n1 = city_swap(replicas[i])
                # accept or reject by a Metropolis algorithm
                if dE <= 0 or np.exp(-dE/Ts[i]) > random.rand():
                    Es[i] += dE
                    x0 = replicas[i, n0, 0]
                    y0 = replicas[i, n0, 1]
                    replicas[i, n0, 0] = replicas[i, n1, 0]
                    replicas[i, n0, 1] = replicas[i, n1, 1]
                    replicas[i, n1, 0] = x0
                    replicas[i, n1, 1] = y0
                    if Es[i] < E_min:
                        E_min = Es[i]
                        cities_min[:, :] = replicas[i]
                        min_i = i
        # propose a configuration swap between two randomly chosen neighbouring replicas
        dBeta, dE, n = replica_swap(replicas, Ts, Es)
        swap_trial_rec[s] = n
        # accept or reject
        if dE*dBeta >= 0 or np.exp(dE*dBeta) > random.rand():
            replica_1 = replicas[n].copy()
            replica_2 = replicas[n+1].copy()
            replicas[n] = replica_2
            replicas[n+1] = replica_1
            first = Es[n]
            last = Es[n+1]
            Es[n] = last
            Es[n+1] = first
            swap_acc_rec[s] = 1
        if (s + 1) % rec_freq == 0:
            Es_rec[j, :] = Es
            j += 1
        for i in range(M):
            err = abs(Es[i] - H(replicas[i]))
            if err > err_max:
                err_max = err
    return replicas, Es, cities_min, E_min, min_i, Es_rec, Ts, swap_trial_rec, swap_acc_rec, err_max

def record_run(params, res, runs_csv='new_PT_data/runs.csv'):
    '''Writes CSV with PT data'''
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
    def __init__(self, num_replicas, cities_per_replica, layout_seed):
        '''Initialize replicas containing cities with random position'''
        self.layout_seed = layout_seed
        random.seed(layout_seed)
        self.cities = random.rand(cities_per_replica, 2)
        self.replicas = np.array([self.cities for _ in range(num_replicas)])

    def plot_path(self, cities):
        '''Plots closed path though all cities'''
        path = np.append(cities, cities[:1], axis=0)    # closed path through all cities
        dist = H(cities)
        plt.plot(path[:,0], path[:,1], 'o-') 
        plt.title(f'Path though cities\n Path length: {dist}')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.show()

    def run(self, T_min, T_max, num_swap, swap_length, PT_seed, rec_freq=1000, record='none', out_dir='new_PT_data'):
        '''Runs PT. Record: 'none' = nothing is written, 'runs' = one row in runs.csv, 'full' = one row in runs.csv + traj/<run_id>.csv'''
        # record: 'none' = nothing is written
        #         'runs' = one row in runs.csv
        #         'full' = one row in runs.csv + traj/<run_id>.csv
        if record not in ('none', 'runs', 'full'):
            raise ValueError("record must be 'none', 'runs' or 'full'")
        num_swap, swap_length, PT_seed, rec_freq = int(num_swap), int(swap_length), int(PT_seed), int(rec_freq)
        T_min, T_max = float(T_min), float(T_max)
        if record != 'full':
            rec_freq = num_swap # E_rec then holds a single value, no big array

        t0 = time.perf_counter()
        replicas_final, Es_final, cities_min, E_min, min_i, Es_rec, Ts, swap_trial_rec, swap_acc_rec, err_max = PT(self.replicas, T_min, T_max, num_swap, swap_length, PT_seed, rec_freq)
        t = time.perf_counter() - t0

        M = len(self.replicas)
        N = len(self.cities)
        run_id = f'LayoutSeed{self.layout_seed}_PTSeed{PT_seed}_numReplicas{M}_CitiesPerReplica{N}_Tmin{T_min:.4g}_Tmax{T_max:.4g}_numSwap{num_swap}_SwapLength{swap_length}'

        if record in ('runs', 'full'):
            params = dict(run_id=run_id, layout_seed=self.layout_seed, PT_seed=PT_seed, num_replicas=M, cities_per_replica=N, T_min=T_min, T_max=T_max, num_swap=num_swap, swap_length=swap_length, rec_freq=rec_freq if record == 'full' else 0)
            res = dict(E_init=H(self.cities), E_min=E_min, T_at_min=Ts[min_i], swap_ratio=swap_acc_rec.mean(), num_moves=num_swap*M*swap_length, num_moves_per_replica=num_swap*swap_length, E_err_max=err_max, runtime=t)
            record_run(params, res, f'{out_dir}/runs.csv')

        if record == 'full':
            os.makedirs(f'{out_dir}/traj', exist_ok=True)
            rounds = rec_freq*np.arange(1, len(Es_rec) + 1)
            np.savetxt(f'{out_dir}/traj/{run_id}.csv', np.column_stack((rounds, rounds*swap_length, Es_rec)), delimiter=',', comments='', fmt=['%d', '%d'] + ['%.17g']*M, header='round,steps_per_replica,' + ','.join(f'E_T{i}' for i in range(M)))
            os.makedirs(f'{out_dir}/tours', exist_ok=True)
            np.savez_compressed(f'{out_dir}/tours/{run_id}.npz', replicas_init=self.replicas, replicas_final=replicas_final, cities_min=cities_min, Ts=Ts, swap_trials=swap_trial_rec, swap_acc=swap_acc_rec)
        return replicas_final, cities_min

    def brute_force(self):
        '''Computes the shortest path by brute force'''
        shortest_tour = None
        shortest_distance = float('inf')
        for order in permutations(range(len(self.cities))):
            tour = self.cities[list(order)]
            distance = H(tour)
            if distance < shortest_distance:
                shortest_distance = distance
                shortest_tour = tour
        return shortest_tour, shortest_distance


#   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -

if __name__ == '__main__':
    seed = 42

    num_replicas = 10
    cities_per_replica = 100
    num_swap = 25_3000
    swap_length = 100
    T_max = 1.5/cities_per_replica
    T_min = T_max*1e-1

    TS = TSP(num_replicas, cities_per_replica, seed)
    TS.plot_path(TS.replicas[0])

    # warm-up: compiles the Numba functions (nothing is recorded)
    TS.run(T_min, T_max, 2, 2, seed+1000, record='none')

    # for PT_seed in range(1000, 1100):
    #     TS.run(T_min, T_max, num_swap, swap_length, PT_seed, record='runs')

    # record = 'none' | 'runs' | 'full'
    replicas_final, cities_min = TS.run(T_min, T_max, num_swap, swap_length, seed+1000, rec_freq=1, record='full')
    TS.plot_path(cities_min)

    # shortest_tour, shortest_distance = TS.brute_force()
    # print(shortest_distance)

#   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -   -