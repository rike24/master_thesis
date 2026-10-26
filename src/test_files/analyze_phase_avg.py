"""
This file contains numerical analysis of the truncation for general squeezed coherent states.
"""

import os, sys, inspect
import numpy as np
import qutip as qt
from scipy.signal import find_peaks

current_dir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir) 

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
opt_p = [2, 0.1, 0.1]

# for testing: set n and k
n_values = 100
n_values += 1
k = 10

# calculate the series values for certain truncations
matrix_values = np.zeros((n_values, k+1, k+1), dtype=complex)
for n in range(0, n_values):
    matrix_values[n] = phase_avg_optimization_matrix(opt_p, k, n, a, alpha_r)

# save intermediate data and read in if previously saved


# plot decay of the coefficients
n_witness = 100
witness_diag = witness_phase_avg_diagonal(n_witness, a, alpha_r)
witness_diag_10 = witness_phase_avg_diagonal(n_witness, a, 10)
witness_diag_00 = witness_phase_avg_diagonal(n_witness, a, 0)
witness_diag_01 = witness_phase_avg_diagonal(n_witness, a, 1)

plt.figure()
plt.plot(np.arange(0, n_witness), witness_diag_10, label=r'$|\alpha|$=10', linestyle='', marker='.', color='b')
plt.plot(np.arange(0, n_witness), witness_diag_01, label=r'$|\alpha|$=1', linestyle='',  marker='.', color='orange')
plt.plot(np.arange(0, n_witness), witness_diag_00, label=r'$|\alpha|$=0', linestyle='',  marker='.', color='g')
plt.plot(np.arange(0, n_witness), np.exp(-2*10**2)*np.ones(n_witness), linestyle=':', color='b')
plt.plot(np.arange(0, n_witness), np.exp(-2*1**2)*np.ones(n_witness), linestyle=':', color='orange')
plt.plot(np.arange(0, n_witness), np.exp(-2*0**2)*np.ones(n_witness), linestyle=':', color='g')
plt.xlabel(r"n")
plt.ylabel(r"$|W{nn}|$")
#plt.yscale('log')
plt.title("Diagonal witness elements")
plt.legend()
plt.savefig(os.path.join(out_dir, "truncation_witness_prefactors.png"))

n_witness = 10000
witness_diag_2 = witness_phase_avg_diagonal(n_witness, a, 2)
peaks, _ = find_peaks(witness_diag_2, distance=50, height=0.00001)
x = np.arange(0, n_witness)

plt.figure()
#plt.plot(x, witness_diag_2, label=r'$|\alpha|$=2', linestyle='', marker='.')
plt.plot(x[peaks], witness_diag_2[peaks], label=r'Maxima, $|\alpha|$=2', color='b')
plt.plot(x, np.exp(-2*2**2)*np.ones(len(x)), linestyle=':', color='b')
plt.xlabel(r"n")
plt.ylabel(r"$|W{nn}|$")
plt.yscale('log')
plt.title("Diagonal witness elements")
plt.legend()
plt.savefig(os.path.join(out_dir, "truncation_witness_prefactors_long.png"))


# plot the behavior of one matrix element
plt.figure()
plt.plot(np.arange(0, n_values), np.abs(matrix_values[:,0,0]), label='0,0')
plt.plot(np.arange(0, n_values), np.abs(matrix_values[:,k,0]), label='{},0'.format(k))
plt.plot(np.arange(0, n_values), np.abs(matrix_values[:,1,2]), label='1,2')
plt.xlabel("number of terms")
plt.ylabel("absolute summation value")
plt.title("Phase average optimization matrix elements truncation")
plt.legend()
plt.savefig(os.path.join(out_dir, "truncation_matrix_elements.png"))


# plot the absolute values of the sequences elements
# if the summation elements correspond to a sequence approaching zero, with Leibniz criteria the series converges
series = np.insert(matrix_values, 0, np.zeros((k+1, k+1), dtype=complex), axis=0)
summation_sequence = np.diff(series, axis=0)

plt.figure()
plt.plot(np.arange(0, n_values), np.abs(summation_sequence[:,0,0]), label='0,0')
plt.plot(np.arange(0, n_values), np.abs(summation_sequence[:,k,0]), label='{},0'.format(k))
plt.xlabel("number of terms")
plt.ylabel("absolute value of sequence")
plt.yscale('log')
plt.title("Phase average optimization matrix elements truncation")
plt.legend()
plt.savefig(os.path.join(out_dir, "truncation_sequence_leibniz.png"))


# plot the frobenius matrix norm 
norm_values = []
for n in range(0, n_values):
    norm_values.append(np.linalg.norm(matrix_values[n]))

plt.figure()
plt.plot(np.arange(0, n_values), norm_values)
plt.xlabel(r"number of terms $N$")
plt.ylabel(r"$||M_N||$")
plt.title("Norm of phase average optimization matrix")
plt.savefig(os.path.join(out_dir, "truncation_norm.png"))


# plot error estimate of the series
norm_diff_values = []
for n in range(0, n_values):
    norm_diff_values.append(np.linalg.norm(summation_sequence[n]))

plt.figure()
plt.plot(np.arange(0, n_values), norm_diff_values)
plt.xlabel(r"number of terms $N$")
plt.ylabel(r"$||M_N-M_{N-1}||$")
plt.yscale('log')
plt.title("Norm of phase average optimization matrix")
plt.savefig(os.path.join(out_dir, "truncation_norm_diff.png"))

norm_diff_values = []
for n in range(0, n_values):
    norm_diff_values.append(np.linalg.norm(matrix_values[n]-matrix_values[-1]))

plt.figure()
plt.plot(np.arange(0, n_values), norm_diff_values)
plt.xlabel(r"number of terms $N$")
plt.ylabel(r"$||M_N-M_{100}||$")
plt.yscale('log')
plt.title("Norm of phase average optimization matrix")
plt.savefig(os.path.join(out_dir, "truncation_norm_diff_final.png"))


# plot the behavior of the maximum eigenvalue
max_eig_values = [0]
for n in range(0, n_values):
    max_eig_values.append(np.max(np.real(np.linalg.eigvals(matrix_values[n]))))

plt.figure()
plt.plot(np.arange(0, n_values), max_eig_values[1::])
plt.xlabel(r"number of terms $N$")
plt.ylabel(r"max$(\lambda_N)$")
plt.yscale('log')
plt.title("Max eigenvalue of phase average optimization matrix")
plt.savefig(os.path.join(out_dir, "truncation_max_eigenvalue.png"))

plt.figure()
plt.plot(np.arange(0, n_values), np.abs(np.diff(max_eig_values, axis=0)))
plt.xlabel(r"number of terms $N$")
plt.ylabel(r"max$(\lambda_N)$-max$(\lambda_{N-1})$")
plt.yscale('log')
plt.title("Max eigenvalue of phase average optimization matrix")
plt.savefig(os.path.join(out_dir, "truncation_max_eigenvalue_diff.png"))

plt.figure()
plt.plot(np.arange(0, n_values), np.abs(max_eig_values[:-1]-max_eig_values[-1]))
plt.xlabel(r"number of terms $N$")
plt.ylabel(r"max$(\lambda_N)$-max$(\lambda_{100})$")
plt.yscale('log')
plt.title("Max eigenvalue of phase average optimization matrix")
plt.savefig(os.path.join(out_dir, "truncation_max_eigenvalue_diff_final.png"))



