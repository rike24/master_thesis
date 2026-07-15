# testing file 

import os
import math
import numpy as np
import qutip as qt
import scipy as sp
import random as rnd
import heapq
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import cm

from stellar_witness import *
from phase_avg_witness import *



# some testing

# set parameters for hilbertspace and complex coordinate definition
n_trunc = 32    # even dimension
g = np.sqrt(2)  # set unit scaling factor hbar = 2 / g**2

# define phase space grid sample
phase_space_limit = 4
n_points = 2000
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)

# set state to analyze
n_fock = 2
psi = qt.fock_dm(n_trunc, n_fock)

alpha_r, a = select_alpha_fock(n_fock, xvec)

# file handling
cwd = os.getcwd()
out_dir_pa = os.path.join(cwd, "data")
if not os.path.exists(out_dir_pa):
    os.makedirs(out_dir_pa)


thresholds = compute_phase_avg_thresholds(n_trunc, a, alpha_r, k_min=0, k_max=3, n_attempts=20, output=True)
#save_thresholds_phase_avg(os.path.join(out_dir_pa, "thresholds_phase_avg.npz"), n_trunc, a, alpha_r, thresholds, k_min=0, k_max=3)


witness = witness_phase_avg(n_trunc, a, alpha_r)
measure = np.abs((psi * witness).tr())
thresholds, k, n_trunc, a, alpha_r = open_thresholds_phase_avg(os.path.join(out_dir_pa, "thresholds_phase_avg.npz"))
stellar_rank = evaluate_stellar_rank(witness, thresholds, k, psi)

print("Stellar rank for n_fock = {} is {}".format(n_fock, stellar_rank))
print("Measure = {}".format(measure))
print("Thresholds = {}".format(thresholds))


