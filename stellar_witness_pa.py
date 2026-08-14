# testing file 

import numpy as np
import qutip as qt
import matplotlib.pyplot as plt

from stellar_witness import *



def dis_parity_pi_phase_average(k, a, alpha, opt_p, n_phases=100):
    """
    Calculate the phase averaged optimization matrix for the eigenvalue problem of the witness operator,
    for the threshold computation. Here we commpute the phase average numerically by sampling the phase space.
        
    Parameters:
    k (int):                  matrix index, bra number state of projection.
    a (ndarray, float):       Weights for the point selection.
    alpha (ndarray, float):   Point selection in phase space.
    opt_p (3xfloat, ndarray): list of real optimization parameters, [Re(gamma), Im(gamma), r], phi=0 added for consistency
    n_phases (int):           number of phase samples for the numerical phase average.
        
    Returns:
    (k+1, k+1) ndarray: matrix expression of the phase average of the pi matrix.
    """
    alpha_r = np.abs(alpha)
    theta = np.linspace(0, 2 * np.pi, n_phases)
    opt_p.append(0.0)  # add phi=0 for the phase average

    pa_matrix = np.zeros((k + 1, k + 1), dtype=complex)
    for j in range(n_phases):
        pa_matrix += dis_parity_pi(k, a, alpha_r*np.exp(1.0j*theta[j]), opt_p)
    pa_matrix /= n_phases
    
    return pa_matrix


def eig_pi_pa(opt_p, k, a, alpha):
    """
    Calculate the maximum eigenvalue of the phase averaged optimization matrix for the eigenvalue problem of the witness operator,
    for the threshold computation. 
            
    Parameters:
    k (int):                  matrix index, bra number state of projection.
    a (ndarray, float):       Weights for the point selection.
    alpha (ndarray, float):   Point selection in phase space.
    opt_p (3xfloat, ndarray): list of real optimization parameters, [Re(gamma), Im(gamma), r]
            
    Returns:
    float: the maximum eigenvalue of the optimization matrix
    """
    max_eigenvalue = 0

    if k == 0:
        max_eigenvalue = dis_parity_pi_phase_average(k, a, alpha, opt_p)[0][0]
        
    else:
        max_eigenvalue = np.linalg.eigvalsh(dis_parity_pi_phase_average(k, a, alpha, opt_p))  
        max_eigenvalue = np.max(max_eigenvalue)

    return np.real(max_eigenvalue) * (-1)  # real part is important to avoid numeric curvature of complex part, prefactor -1 is important to convert the maximization problem to a minimization problem for the optimization algorithm.


def find_threshold(k, a, alpha, n_attempts=10):
    """
    Find the threshold k for the phase averaged witness operator.
        
    Parameters:
    k (int):                  stellar rank threshold number.
    n_truncate (int):         the truncation level of the Hilbert space, effectively the sum truncation for
                              the phase symmetric witness operator.
    opt_p (3xfloat, ndarray): list of real optimization parameters, [r, Re(gamma), Im(gamma)]
    a (ndarray, float):       Weights for the point selection.
    alpha (ndarray, float):   Radii of point selection.
        
    Returns:
    float: the threshold k for the phase averaged witness operator.
    """
    best_threshold = None

    for _ in range(n_attempts):

        try:
            initial_guess = [
                rnd.uniform(-4, 4),
                rnd.uniform(-4, 4),
                rnd.uniform(0, 2)
            ]

            result1 = sp.optimize.minimize(
                eig_pi_pa,
                initial_guess,
                args=(k, a, alpha),
                method='Nelder-Mead'
            )

            if not np.all(np.isfinite(result1.x)):
                continue

            result2 = sp.optimize.minimize(
                eig_pi_pa,
                result1.x,
                args=(k, a, alpha),
                method='BFGS'
            )

            if not np.all(np.isfinite(result2.x)):
                continue

            threshold = -eig_pi_pa(result2.x, k, a, alpha)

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

