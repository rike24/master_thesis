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
opt_p = [1.0, -1.0, 0.5]

matrices = []
for n in n_phases:
    matrices.append(dis_parity_pi_phase_average(k, a, alpha, opt_p, n_phases=n))
    print(f"Computed phase averaged pi-matrix for n={n} phases.")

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

def find_threshold(k, a, alpha, n_attempts=10):

    best_threshold = None

    for _ in range(n_attempts):

        try:
            initial_guess = [
                rnd.uniform(-4, 4),
                rnd.uniform(-4, 4),
                rnd.uniform(0, 2)
            ]

            result1 = sp.optimize.minimize(
                eig_pi_pa_matrix,
                initial_guess,
                args=(k, a, alpha),
                method='Nelder-Mead'
            )

            if not np.all(np.isfinite(result1.x)):
                continue

            result2 = sp.optimize.minimize(
                eig_pi_pa_matrix,
                result1.x,
                args=(k, a, alpha),
                method='BFGS'
            )

            if not np.all(np.isfinite(result2.x)):
                continue

            threshold = -eig_pi_pa_matrix(result2.x, k, a, alpha)

            if not np.isfinite(threshold):
                continue

            if best_threshold is None or threshold > best_threshold:
                best_threshold = threshold

        except Exception:
            continue

    if best_threshold is None:
        raise RuntimeError(
            f"No successful optimization found for k={k}, a={a}, alpha={alpha}"
        )

    return best_threshold
