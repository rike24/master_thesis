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
alpha_r = 1

# set optimization parameters to a set of fixed values first
# opt_p (3xfloat, ndarray): list of real optimization parameters, [r, Re(gamma), Im(gamma)]
# reasonable values are within the phase space limit with absolute values between [0,10], 
# however r!=0, otherwise devide by zero and overflow 
opt_p = [0.5, 1, 2]

# for testing: set n and k
n_values = 1000
n_values += 1
k = 3

# calculate the series values for certain truncations
matrix_values = np.zeros((n_values, k+1, k+1), dtype=complex)
matrix_values[0] = phase_avg_opt_matrix_cumsum(opt_p, k, 0, a, alpha_r)
for n in range(1, n_values):
    matrix_values[n] = phase_avg_opt_matrix_cumsum(opt_p, k, n, a, alpha_r, previous_sum=matrix_values[n-1], previous_n=n-1)

# save intermediate data and read in if previously saved

# plot the behavior of one matrix element
plt.figure()
plt.plot(np.arange(0, n_values), np.abs(matrix_values[:,0,0]), label='0,0')
plt.plot(np.arange(0, n_values), np.abs(matrix_values[:,k,0]), label='{},0'.format(k))
plt.xlabel("number of terms")
plt.ylabel("absolute summation value")
plt.title("Phase average optimization matrix elements truncation")
plt.legend()
plt.savefig(os.path.join(out_dir, "truncation_matrix_elements.png"))

# plot the absolute values of the sequences elements
# if the summation elements correspond to a sequence approaching zero, with Leibniz criteria the series converges
cumsum_series = np.insert(matrix_values, 0, np.zeros((k+1, k+1), dtype=complex), axis=0)
summation_sequence = np.diff(cumsum_series, axis=0)

plt.figure()
plt.plot(np.arange(0, n_values), np.abs(summation_sequence[:,0,0]), label='0,0')
plt.plot(np.arange(0, n_values), np.abs(summation_sequence[:,k,0]), label='{},0'.format(k))
plt.xlabel("number of terms")
plt.ylabel("absolute value of sequence")
plt.title("Phase average optimization matrix elements truncation")
plt.legend()
plt.savefig(os.path.join(out_dir, "truncation_series_leibniz.png"))

# plot the behavior of the sum
# plot error estimate of the series

