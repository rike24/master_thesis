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



def witness_phase_avg_diagonal(n_truncate, a, alpha_r):
    """
    Returns the phase averaged diplaced parity operator for a given truncation.
    
    Parameters:
    n_truncate (int):           The truncation level.
    a (ndarray, float):         Weights for the point selection.
    alpha_r (ndarray, float):   Radii of point selection.
    
    Returns:
    1-D array: The diagonal elements of the phase averaged displaced parity operator.
    """

    witness_diagonal = np.zeros(n_truncate)
    
    for i in range(n_truncate):

        if isinstance(alpha_r, (list, np.ndarray)) and isinstance(a, (list, np.ndarray)):

            for j in range(len(a)):

                witness_diagonal[i] += a[j] * (-1)**i * np.exp(-2*alpha_r[j]**2) * sp.special.eval_laguerre(i, 4*alpha_r[j]**2)

        else: # for one point selection, alpha_r and a are scalars
            witness_diagonal[i] = a * (-1)**i * np.exp(-2*alpha_r**2) * sp.special.eval_laguerre(i, 4*alpha_r**2)

    return witness_diagonal


def witness_phase_avg(n_truncate, a, alpha_r):
    """
    Returns the phase averaged diplaced parity operator for a given truncation.
    
    Parameters:
    n_truncate (int): The truncation level.
    a (ndarray, float):         Weights for the point selection.
    alpha_r (ndarray, float):   Radii of point selection.
    
    Returns:
    Qobj: The witness operator as a Qobj.
    """

    witness_matrix = np.eye(n_truncate)

    witness_diagonal = witness_phase_avg_diagonal(n_truncate, a, alpha_r)

    np.fill_diagonal(witness_matrix, witness_diagonal)

    return qt.Qobj(witness_matrix)


def gds_element(opt_p, l, n):
    """
    Calculate element of generalized displaced squeezed state, with real squeezing
    and complex displacement. Eq. 26 in Fiurasek.
    
    Parameters:
    l (int): matrix index, bra number state of projection.
    n (int): matrix index, ket number state of generalized state.
    opt_p (3xfloat, ndarray): list of real optimization parameters, [r, Re(gamma), Im(gamma)]
    
    Variables:
    r (float): Real squeezing parameter.
    gamma (complex float): Complex displacement parameter.
    
    Returns:
    float: matrix element of <l|D(gamma)S(r)|n>
    """
    r = opt_p[0]
    gamma = opt_p[1] + 1.0j * opt_p[2]
    
    mu = np.cosh(r)
    nu = np.sinh(r)

    coeff_n = np.zeros(n+1)
    coeff_l = np.zeros(l+1)
    
    gds_sum = 0
    for j in range(np.min([l,n])):
        
        coeff_n[n-j] = 1
        coeff_l[l-j] = 1

        gds_sum += (
            2**j * 1.0j**(l-j) * nu**(-j)
            *np.polynomial.hermite_e.hermeval(x=np.conjugate(gamma) / np.emath.sqrt(2*mu*nu), c=coeff_n)
            *np.polynomial.hermite_e.hermeval(x=(mu*gamma - nu*np.conjugate(gamma)) / np.emath.sqrt(-2*mu*nu), c=coeff_l)
            / (math.factorial(j)*math.factorial(n-j)*math.factorial(l-j))
        )
    
    gds_element = (
        np.sqrt(math.factorial(l)*math.factorial(n)/mu)
        *np.sqrt(nu/(2*mu))**(l+n)
        *np.exp(-np.abs(gamma)**2 / 2 + nu*np.conjugate(gamma)**2 / (2*mu))
        *gds_sum
    )
    
    return gds_element


def gds_matrix(opt_p, k, n_fock):
    """
    Calculate matrix of generalized displaced squeezed state, with real squeezing
    and complex displacement.
    
    Parameters:
    opt_p (3xfloat, ndarray): list of real optimization parameters, [r, Re(gamma), Im(gamma)]
    k (int):      matrix index, bra number state of projection.
    n_fock (int): the number of the fock state to comepute general displaced squeezed state.
    
    Returns:
    (k+1, k+1) ndarray: matrix expression of <l'|D(gamma)S(r)|n><n|D*(gamma)S*(r)|l> for l,l' = 0,1,...,k
    """
    
    gds = np.zeros((k+1, n_fock), dtype=complex)

    for l in range(k+1):

        for n in range(n_fock):

            gds[l,n] = gds_element(opt_p, l, n) 
    
    gds_matrix = np.dot(gds, gds.T.conj())

    #gds_op = qt.Qobj(gds_matrix)

    return gds_matrix


def phase_avg_optimization_matrix(opt_p, k, n_truncate, a, alpha_r):
    """
    Calculate optimization matrix for the eigenvalue problem of the phase averaged witness operator,
    for the threshold computation.
    
    Parameters:
    opt_p (3xfloat, ndarray): list of real optimization parameters, [r, Re(gamma), Im(gamma)]
    k (int):                  matrix index, bra number state of projection.
    n_truncate (int):         the truncation level of the Hilbert space, effectively the sum truncation for
                              the phase symmetric witness operator.
    a (ndarray, float):       Weights for the point selection.
    alpha_r (ndarray, float): Radii of point selection.
    
    Returns:
    (k+1, k+1) ndarray: matrix expression of <m'|D(gamma)S(r)|n><n|D*(gamma)S*(r)|m> for m,m' = 0,1,...,k
    """

    pha_opt_matrix = np.zeros((k+1, k+1), dtype=complex)

    witness_diagonal = witness_phase_avg_diagonal(n_truncate, a, alpha_r)

    for n in range(n_truncate):
        pha_opt_matrix += gds_matrix(opt_p, k, n) * witness_diagonal[n]
    
    return pha_opt_matrix


def phase_avg_opt_eig(opt_p, k, n_truncate, a, alpha_r): 
    """
    Calculate the maximum eigenvalue of the optimization matrix for the threshold computation
    of the phase averaged witness operator. This function is used in the optimization routine to find the threshold k,
    which uses scipy.optimize.minimize to minimize the negative of the maximum eigenvalue of the optimization matrix. 
    The returned value is multiplied by -1 to convert the maximization problem into a minimization problem. To circumvent
    unexpected behavior we return the real part of the meximum eigenvalue. In theory, the phase averaged optimization matrix
    is hermitian and its eigenvalues should be real.
    
    Parameters:
    opt_p (3xfloat, ndarray): list of real optimization parameters, [r, Re(gamma), Im(gamma)]
    k (int):                  matrix index, bra number state of projection.
    n_truncate (int):         the truncation level of the Hilbert space, effectively the sum truncation for
                              the phase symmetric witness operator.
    a (ndarray, float):       Weights for the point selection.
    alpha_r (ndarray, float): Radii of point selection.
    
    Returns:
    float: the maximum eigenvalue of the optimization matrix
    """

    pha_opt_matrix = phase_avg_optimization_matrix(opt_p, k, n_truncate, a, alpha_r)

    max_eig = np.max(np.linalg.eigvals(pha_opt_matrix))

    if not np.isreal(max_eig):
        print("Warning: Maximum eigenvalue is not real. Returning the real part.")
        max_eig = np.real(max_eig)
    
    return -1*max_eig 


def find_threshold(k, n_truncate, a, alpha_r, n_attempts=10): # needs to be adapted for multiple points, new formalism
    """
    Find the threshold k for the phase averaged witness operator.
    
    Parameters:
    k (int):                    stellar rank threshold number.
    n_truncate (int):           the truncation level of the Hilbert space, effectively the sum truncation for
                                the phase symmetric witness operator.
    opt_p (3xfloat, ndarray):   list of real optimization parameters, [r, Re(gamma), Im(gamma)]
    a (ndarray, float):         Weights for the point selection.
    alpha_r (ndarray, float):   Radii of point selection.
    
    Returns:
    float: the threshold k for the phase averaged witness operator.
    """

    best_threshold = None

    for _ in range(n_attempts):

        try:
            initial_guess = [
                rnd.uniform(-4, 4),
                rnd.uniform(-4, 4),
                rnd.uniform(0, 2),
                rnd.uniform(0, np.pi / 4)
            ]

            result1 = sp.optimize.minimize(
                phase_avg_opt_eig,
                initial_guess,
                args=(k, n_truncate, a, alpha_r),
                method='Nelder-Mead'
            )

            if not np.all(np.isfinite(result1.x)):
                continue

            result2 = sp.optimize.minimize(
                phase_avg_opt_eig,
                result1.x,
                args=(k, a, alpha_r),
                method='BFGS'
            )

            if not np.all(np.isfinite(result2.x)):
                continue

            threshold = -phase_avg_opt_eig(result2.x, k, a, alpha_r)

            if not np.isfinite(threshold):
                continue

            if best_threshold is None or threshold > best_threshold:
                best_threshold = threshold

        except Exception:
            continue

    if best_threshold is None:
        raise RuntimeError(
            f"No successful optimization found for k={k}, a={a}, alpha={alpha_r}"
        )

    return best_threshold



