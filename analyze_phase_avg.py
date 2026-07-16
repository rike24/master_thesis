import os
import numpy as np
import qutip as qt
import matplotlib.pyplot as plt

from stellar_witness import *
from phase_avg_witness import *

# show convergence for one point construction a=1, alpha_r in [0,10]
a = 1
alpha_r = 1

# set optimization parameters to a set of fixed values first
# opt_p (3xfloat, ndarray): list of real optimization parameters, [r, Re(gamma), Im(gamma)]
opt_p = [0.5, 1, 2]

# for testing: set n and k
n_truncate = 10
k = 3

print(phase_avg_optimization_matrix(opt_p, k, n_truncate, a, alpha_r))


