# testing file 

import numpy as np
import qutip as qt
import matplotlib.pyplot as plt

from stellar_witness import *


# test numerical method of the phase averaged pi function
n_phases = np.linspace(10, 500, 50, dtype=int)

k = 5
a = np.array([0.5, -0.5])
alpha = np.array([1.0, 2.0j])
opt_p = [1.0, -1.0, 0.5, 0.0]

matrices = []
for n in n_phases:
    matrices.append(dis_parity_pi_phase_average(k, a, alpha, opt_p, n_phases=n))
    #print(matrices[-1])
    print(f"Computed phase averaged pi-matrix for n={n} phases.")

# plot behavior of the eigenvalues to test convergence of the numerical method
def eig_pi_pa(matrix):
    
    eigenvalue = 0
    if k == 0:
        eigenvalue = matrix[0][0]
        
    else:
        eigenvalue = np.linalg.eigvalsh(matrix)
        eigenvalue = np.max(eigenvalue)

    return np.real(eigenvalue) * (-1)  

eigenvalues = []
for matrix in matrices:
    eigenvalues.append(eig_pi_pa(matrix))

# plot the eigenvalues
plt.figure()
plt.title("Eigenvalues of Phase Averaged Pi-Matrix")
plt.xlabel("Number of Phases")
plt.ylabel("Eigenvalue")
plt.plot(n_phases, eigenvalues, 'o-')
plt.show()

# plot the difference of the norm for consecutive matrices
norm_diffs = []
for i in range(1, len(matrices)):
    norm_diffs.append(np.linalg.norm(matrices[i] - matrices[i-1]))

plt.figure()
plt.title("Difference of Norm for Consecutive Matrices")
plt.xlabel("Number of Phases")
plt.ylabel("Norm Difference")
plt.plot(n_phases[1:], norm_diffs, 'o-')

plt.show()
