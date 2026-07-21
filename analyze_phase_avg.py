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
matrix_values = np.zeros((n_values, k+1, k+1), dtype=complex)
for n in range(0, n_values):
    matrix_values[n] = phase_avg_optimization_matrix(opt_p, k, n, a, alpha_r)

# save intermediate data and read in if previously saved


# plot decay of the coefficients
n_witness = 10000
witness_diag = witness_phase_avg_diagonal(n_witness, a, alpha_r)

plt.figure()
plt.plot(np.arange(0, n_witness), np.abs(witness_diag))
plt.xlabel(r"n")
plt.ylabel(r"$|W{nn}|$")
plt.yscale('log')
plt.title("Diagonal witness elements")
plt.savefig(os.path.join(out_dir, "truncation_witness_prefactors.png"))


# plot the behavior of one matrix element
plt.figure()
plt.plot(np.arange(0, n_values), matrix_values[:,0,0], label='0,0')
plt.plot(np.arange(0, n_values), matrix_values[:,k,0], label='{},0'.format(k))
plt.plot(np.arange(0, n_values), matrix_values[:,1,2], label='1,2')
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

    print(max_eig_values[n])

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



