import os
import numpy as np
import qutip as qt
import matplotlib.pyplot as plt

from stellar_witness import *
from phase_avg_witness import *

# handle file and directory paths
cwd = os.getcwd()
out_dir = os.path.join(cwd, "figures")
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

# show convergence for one point construction a=1, alpha_r in [0,10]
a = 1
alpha_r = 3

# set optimization parameters to a set of fixed values first
# opt_p (3xfloat, ndarray): list of real optimization parameters, [r, Re(gamma), Im(gamma)]
# reasonable values are within the phase space limit with absolute values between [0,10], 
# however r!=0, otherwise devide by zero and overflow 
opt_p = [0.5, 1, 2]

# for testing: set n and k
n_values = 100
n_values += 1
k = 3

# calculate the series values for certain truncations
max_eig_values = []
matrix_values = np.zeros((n_values, k+1, k+1), dtype=complex)
for n in range(0, n_values):
    matrix_values[n] = phase_avg_optimization_matrix(opt_p, k, n, a, alpha_r)
    max_eig_values.append(np.max(np.real(np.linalg.eigvals(matrix_values[n]))))


