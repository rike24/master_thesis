import os, sys, inspect
import numpy as np
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir) 

from stellar_witness import *


# test if the pi matrix expressions are equivalent
def test_pi_matrix():
    """
    Compare both expressions of the pi-matrices.
    """
    #  FIRST TEST
    # for k=7, z=random complex number
    k = 4
    z = np.random.uniform(0, 5) + 1j * np.random.uniform(0, 5)
    pi_matr_simple = pi_matrix_simplified(k, z)
    pi_matr = pi_matrix(k, z)

    test = True
    for i in range(k + 1):
        for j in range(k + 1):
            if np.abs(np.real(pi_matr[i, j]) - np.real(pi_matr_simple[i, j])) > 1e-8:
                print("Error in real part of pi_matrix at index (", i, ",", j, "):", np.real(pi_matr[i, j]), "vs", np.real(pi_matr_simple[i, j]))
                test = False
            if np.abs(np.imag(pi_matr[i, j]) - np.imag(pi_matr_simple[i, j])) > 1e-8:
                print("Error in imaginary part of pi_matrix at index (", i, ",", j, "):", np.imag(pi_matr[i, j]), "vs", np.imag(pi_matr_simple[i, j]))
                test = False
    if not test:
        print("Error test: pi_matrix(), the simplified expression does not match the original expression.")
    
    else:
        print("No errors found in pi_matrix()")

    print()


# test numerical method of the phase averaged pi function
n_phases = np.linspace(10, 500, 50, dtype=int)
n_high = 2000

k = 5
a = np.array([0.5, -0.5])
alpha = np.array([1.0, 2.0j])
opt_p = [1.0, -1.0, 0.5]

matrices = []
for n in n_phases:
    matrices.append(dis_parity_pi_phase_average(k, a, alpha, opt_p, n_phases=n))
    print(f"Computed phase averaged pi-matrix for n={n} phases.")
matrix_high = dis_parity_pi_phase_average(k, a, alpha, opt_p, n_phases=n_high)
print(f"Computed phase averaged pi-matrix for n={n_high} phases.")

# plot behavior of the eigenvalues to test convergence of the numerical method
def eig_pi_pa_matrix(matrix):
    
    eigenvalue = 0
    if k == 0:
        eigenvalue = matrix[0][0]
        
    else:
        eigenvalue = np.linalg.eigvalsh(matrix)
        eigenvalue = np.max(eigenvalue)

    return np.real(eigenvalue) * (-1)  

eigenvalues = []
for matrix in matrices:
    eigenvalues.append(eig_pi_pa_matrix(matrix))
eigenvalue_high = eig_pi_pa_matrix(matrix_high)

# plot the eigenvalues
plt.figure()
plt.title("Eigenvalues of Phase Averaged Pi-Matrix")
plt.xlabel(r"$N_{\theta}$")
plt.ylabel("maximum eigenvalue")
plt.plot(n_phases, eigenvalues, 'o-')
plt.plot(n_high, eigenvalue_high, 's', markersize=10, label=f'N={{n_high}}')
plt.figure()
plt.title("Eigenvalue difference of Phase Averaged Pi-Matrix")
plt.xlabel(r"$N_{\theta}$")
plt.ylabel(r"$|\lambda_{max}(N_{\theta}) - \lambda_{max}(N_{\theta}-1)|$")
plt.yscale('log')
plt.plot(n_phases[:-1], np.diff(eigenvalues), 'o-')

plt.figure()
plt.title("Eigenvalue difference of Phase Averaged Pi-Matrix")
plt.xlabel(r"$N_{\theta}$")
plt.ylabel(r"$|\lambda_{max}(N_{\theta}) - \lambda_{max}(2000)|$")
plt.yscale('log')
plt.plot(n_phases, np.abs(np.array(eigenvalues) - eigenvalue_high), 'o-')

# plot the difference of the norm for consecutive matrices
norm_diffs = []
norm_diffs_final = []
for i in range(len(matrices)):
    #norm_diffs.append(np.linalg.norm(matrices[i] - matrices[i-1]))
    norm_diffs_final.append(np.linalg.norm(matrices[i] - matrix_high))

#plt.figure()
#plt.title("Difference of Norm for Consecutive Matrices")
#plt.xlabel(r"$N_{\theta}$")
#plt.ylabel(r"$||O^{PA}_k(N_{\theta}) - O^{PA}_k(N_{\theta}-1)||_2$")
#plt.yscale('log')
#plt.plot(n_phases[1:], norm_diffs, 'o-')

plt.figure()
plt.title("Difference of Norm for Matrices")
plt.xlabel(r"$N_{\theta}$")
plt.ylabel(r"$||O^{PA}_k(N_{\theta}) - O^{PA}_k(2000)||_2$")
plt.yscale('log')
plt.plot(n_phases, norm_diffs_final, 'o-')

plt.show()


