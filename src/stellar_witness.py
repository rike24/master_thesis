#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Feb 19 16:50:32 2024

@author: oliver
"""

import math
import numpy as np
import qutip as qt
import scipy as sp
import random as rnd
import matplotlib as mpl
import matplotlib.pyplot as plt

from scipy.signal import find_peaks
from matplotlib import cm


####################################################################################
# 
#  Section to define classes of states
# 
# ##################################################################################

def binomial_state(n_truncate, fock_states=(0,4)):
    out = qt.fock(n_truncate, fock_states[0]) 
    for i in range(1, len(fock_states)):
        out = out + qt.fock(n_truncate, fock_states[i])
    return qt.ket2dm(out.unit())


def exp_cat_state(n_truncate, amplitude):
    out = qt.coherent(n_truncate, amplitude) - qt.coherent(n_truncate, -1.0 * amplitude)
    return qt.ket2dm(out.unit())


def GKP(mu, Delta, n_max, n_truncate):
    """
    Creates the normalizable logical square GKP state.
    The implementation is based on the formula (7.7a) of the paper
    by V. V. Albert et al., Performance and structure of single-mode bosonic
    codes [PRA 97 032346 (2018)].

    Parameters
    ----------
    Delta: float
        Squeezing noise. between 0.25 and 0.5
    mu: int
        used to choose either zero-logical or one-logical GKPS state.
    n_max: int
        Determines the maximum number of peaks to be considered.
        The number of peaks is given by :math:`2 n_{max} + 1` Timo says 15. Maybe 20 to be safe?

    n_truncate: int
        Fock space cut-off.

    :return:
        qutip ket-state
        Normalized GKP state.

    """

    psi0 = qt.fock(n_truncate, 0)
    squeezing = qt.squeeze(n_truncate, -np.log(Delta))

    out = 0
    for n in range(-n_max, n_max):
        out += (
            np.exp((-np.pi / 2) * Delta ** 2 * (2 * n + mu) ** 2)
            * qt.displace(n_truncate, np.sqrt(np.pi / 2) * (2 * n + mu))
            * squeezing
        ) * psi0

    return qt.ket2dm(out.unit())


def fock_1(n_truncate):
    out = qt.fock(n_truncate, 1)
    return qt.ket2dm(out.unit())


def fock_2(n_truncate):
    out = qt.fock(n_truncate, 2)
    return qt.ket2dm(out.unit())


####################################################################################
# 
#  Section to define other usefull gates / operations
# 
# ##################################################################################

def rotate(n_truncate, phi):
    """
    Returns the rotation operator for a given truncation and phase angle.
    
    Parameters:
    n_truncate (int): The truncation level.
    phi (float): The phase angle.
    
    Returns:
    Qobj: The rotation operator as a Qobj.
    """
    R = (1.0j * phi * qt.num(n_truncate)).expm()
    return R


def phase_average(rho, n_samples=1000):
    """
    Perform phase randomization on a given density matrix rho.
    
    Parameters:
    rho (Qobj): The input density matrix to be phase randomized.
    n_samples (int): Number of random phase samples to average over.
    
    Returns:
    Qobj: The phase-randomized density matrix.
    """
    # Initialize the phase-randomized density matrix
    rho_randomized = qt.Qobj(np.zeros(rho.shape), dims=rho.dims)

    #theta = np.random.uniform(0, 2 * np.pi, n_samples)  # for uniformly sampled phases 
    theta = np.linspace(0, 2 * np.pi, n_samples) # for eqidistant sample of the phase space
    
    # Generate random phases and apply them to the density matrix
    for i in range(n_samples):
        
        U_theta = rotate(np.shape(rho)[0], theta[i])
        rho_randomized += U_theta * rho * U_theta.dag()
    
    # Average over the number of samples
    rho_randomized /= n_samples
    
    return rho_randomized


def phase_randomization(rho, n_samples=1000):
    """
    Perform phase randomization on a given density matrix rho.
    
    Parameters:
    rho (Qobj): The input density matrix to be phase randomized.
    n_samples (int): Number of random phase samples to average over.
    
    Returns:
    Qobj: The phase-randomized density matrix.
    """
    # Initialize the phase-randomized density matrix
    rho_randomized = qt.Qobj(np.zeros(rho.shape), dims=rho.dims)

    theta = np.random.uniform(0, 2 * np.pi, n_samples)  # for uniformly sampled phases 
    
    # Generate random phases and apply them to the density matrix
    for i in range(n_samples):
        
        U_theta = rotate(np.shape(rho)[0], theta[i])
        rho_randomized += U_theta * rho * U_theta.dag()
    
    # Average over the number of samples
    rho_randomized /= n_samples
    
    return rho_randomized


def phase_average_theoretical(rho):
    """
    Perform phase average on a given density matrix rho. According to the theoretical definition, 
    the phase average of a density matrix is obtained by keeping only its diagonal elements, 
    as these are invariant under phase rotations.
    
    Parameters:
    rho (Qobj): The input density matrix to be phase averaged.
    
    Returns:
    Qobj: The phase-averaged density matrix.
    """
    # Initialize the phase-averaged density matrix
    rho_averaged = qt.Qobj(np.zeros(rho.shape), dims=rho.dims)

    # return the diagonal elements of the density matrix, which are invariant under phase rotations
    for n in range(np.shape(rho)[0]):
        rho_averaged[n, n] = rho[n, n]
    
    return rho_averaged


####################################################################################
# 
#  Section for constructing the witness with displaced parity measure
# 
# ##################################################################################

def parity(n_truncate):
    par = np.diag([1, -1] * int(np.ceil(n_truncate / 2)))
    par_op = qt.Qobj(par)
    return par_op


def disp_parity(a, alpha, n_truncate):
    par = parity(n_truncate)
    witness = 0
    
    for i in range(len(a)):
        witness = witness + a[i] * qt.displace(n_truncate, alpha[i]) * par * qt.displace(n_truncate, alpha[i]).dag()
    return witness


def pi_element(m, n, z):
    f = 0
    for p in range(min(m, n) + 1):
        temp = 0
        for s in range(m - p + 1):
            for t in range(n - p + 1):
                temp = temp + sp.special.binom(m - p, s) * sp.special.binom(n - p, t) * (1.0j) ** (s - t) * sp.special.eval_hermitenorm(m + n - 2 * p - s - t, 2 * np.real(z)) * sp.special.eval_hermitenorm(s + t, 2 * np.imag(z)) 
        f = f + temp / (math.factorial(p) * math.factorial(m - p) * math.factorial(n - p))
    
    f = f * np.sqrt(math.factorial(m) * math.factorial(n)) * np.exp(-2 * np.abs(z) ** 2)
    return f


def pi_element_simplified(m, n, z):
    """
    Calculate matrix elements n, m of the pi matrix using the simplified formula from typos by chat,
    the result should be identical to the original pi_element function.
        
    Parameters:
    m (int): index of matrix element
    n (int): index of matrix element
    z (complex float): argument of the pi matrix, z, dependent on points and optimization parameters.
        
    Returns:
    (complex float): matrix element nm of the pi matrix
    """
    pi_element_nm = 0
    for p in range(min(m, n) + 1):
        pi_element_nm = pi_element_nm + (-1)**p * (2*z)**(m-p) * (2*np.conj(z))**(n-p) / (math.factorial(p) * math.factorial(m - p) * math.factorial(n - p))
    
    pi_element_nm = pi_element_nm * np.sqrt(math.factorial(m) * math.factorial(n)) * np.exp(-2 * np.abs(z) ** 2)

    return pi_element_nm


def pi_matrix(k, z):
    f = np.zeros((k + 1, k + 1), dtype=complex)
    for i in range(k + 1):
        for j in range(k + 1):
            
            f[i, j] = pi_element(i, j, z)
    return f


def pi_matrix_simplified(k, z):
    f = np.zeros((k + 1, k + 1), dtype=complex)
    for i in range(k + 1):
        for j in range(k + 1):
            
            f[i, j] = pi_element_simplified(i, j, z)
    return f


def pi_arg(alpha, opt_p):
    """
    Calculates the argument of the pi-function z.
            
    Parameters:
    alpha (ndarray, float):   Point selection in phase space.
    opt_p (4xfloat, ndarray): list of real optimization parameters, [Re(gamma), Im(gamma), r, phi]
            
    Returns:
    (complex float): complex argument of pi matrix, z, dependent on points and optimization parameters.
    """
    gamma = opt_p[0] + 1.0j * opt_p[1]
    r = opt_p[2]
    phi = opt_p[3]

    z = gamma + alpha * np.cosh(r) + np.exp(1.0j*phi) * np.conj(alpha) * np.sinh(r)
    
    return z


def dis_parity_pi(k, a, alpha, opt_p):

    f = 0
    if len(a) == 1:
        f = pi_matrix_simplified(k, pi_arg(alpha[0], opt_p))
    else:
        for i in range(len(a)):
            p = pi_matrix_simplified(k, pi_arg(alpha[i], opt_p))
            f = f + a[i] * p
    
    return f


def eig_pi(opt_p, k, a, alpha):
    
    f = 0
    if k == 0:
        f = dis_parity_pi(k, a, alpha, opt_p)[0][0]
        
    else:
        f = np.linalg.eigvalsh(dis_parity_pi(k, a, alpha, opt_p))  # 111
        f = np.max(f)
        # f=np.max(np.abs(f[0]))
        # f=np.max(np.abs(f[0]))
    return np.real(f) * (-1)  #!!!!!


def find_threshold(k, a, alpha, n_attempts=10):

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
                eig_pi,
                initial_guess,
                args=(k, a, alpha),
                method='Nelder-Mead'
            )

            if not np.all(np.isfinite(result1.x)):
                continue

            result2 = sp.optimize.minimize(
                eig_pi,
                result1.x,
                args=(k, a, alpha),
                method='BFGS'
            )

            if not np.all(np.isfinite(result2.x)):
                continue

            threshold = -eig_pi(result2.x, k, a, alpha)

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


def opt_dis(displacement, state, delta):
    
    n_truncate = np.shape(state)[0]
    x = displacement[0]
    y = displacement[1]
    alpha = x + 1.0j * y
    witness = disp_parity(np.array([0.5, -0.5]), np.array([delta, -delta]))
    witness = witness - qt.displace(n_truncate, alpha) * witness * qt.displace(n_truncate, alpha).dag()  
    return np.real((-1) * (state * witness).tr())

    
def opt_wit(state, delta):
    dmax = 5
    initial_guess = [rnd.uniform(0, 1), rnd.uniform(0, 1)]
    bound = ((-dmax, dmax), (-dmax, dmax))
    result = sp.optimize.minimize(opt_dis, initial_guess, args=(state, delta), method="L-BFGS-B", bounds=bound)  # delta is define as displacement +delta - delta, so 0.05d
    # result=sp.optimize.minimize(opt_dis,initial_guess, args=(state,delta), method="BFGS") 
    return [(-1.0) * opt_dis(result.x, state, delta), result.x]


####################################################################################
# 
#  Section for constructing the numerical phase averaged witness
# 
# ##################################################################################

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
    theta = np.linspace(0, 2 * np.pi, n_phases, endpoint=False)
    opt_p_phase = np.append(np.asarray(opt_p), 0.0)  # add phi=0 for the phase average

    pa_matrix = np.zeros((k + 1, k + 1), dtype=complex)
    for j in range(n_phases):
        pa_matrix += dis_parity_pi(k, a, alpha_r*np.exp(1.0j*theta[j]), opt_p_phase)
    pa_matrix /= n_phases

    # Remove tiny numerical non-Hermiticity
    pa_matrix = 0.5 * (pa_matrix + pa_matrix.conj().T)
    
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


def find_threshold_pa(k, a, alpha, n_attempts=10):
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

            result = sp.optimize.minimize(
                eig_pi_pa,
                initial_guess,
                args=(k, a, alpha),
                method='Nelder-Mead',
                options={
                    'maxiter': 2000,
                    'xatol': 1e-8,
                    'fatol': 1e-8
                }
            )

            if not np.all(np.isfinite(result.x)):
                continue

            threshold = -eig_pi_pa(result.x, k, a, alpha)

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


def compute_thresholds_pa(alpha, a, k_min=0, k_max=3, n_attempts=100, output=True):

    threshold_k = []

    for k in range(k_min, k_max + 1):

        threshold = find_threshold_pa(
            k,
            a,
            alpha,
            n_attempts
        )

        if output:
            print(f"k = {k}, threshold = {threshold}")

        threshold_k.append(threshold)

    return threshold_k


def select_alpha_pa(psi_pa, xvec, central_minimum=True):
    """
    Select the minima and maxima of psi_pa along the positive x-axis.
    
    Parameters:
    psi_pa (Qobj):     Phase-averaged quantum state matrix.
    xvec (ndarray):    x-vector defining the Wigner-function range.
    central_minimum (bool): 
                       Whether to include the origin as a minimum
                       with weight -1.
    
    Returns:
    alpha (ndarray):   Sorted phase-space point selection.
    a (ndarray):       Corresponding normalized weights.
    """
    
    # Wigner function of psi_pa along the positive x-axis
    xvec = np.linspace(0, xvec[-1], len(xvec) // 2 + 1)
    W_x = np.asarray(qt.wigner(psi_pa, xvec, 0)).flatten()
    
    # Local maxima
    max_idx, _ = find_peaks(W_x)

    # Local minima
    min_idx, _ = find_peaks(-W_x)
    
    alpha = []
    a = []

    # Add local maxima
    for idx in max_idx:
        alpha.append(xvec[idx])
        a.append(np.sign(W_x[idx]))
    
    # Add local minima
    for idx in min_idx:
        alpha.append(xvec[idx])
        a.append(np.sign(W_x[idx]))
    
    # Add central minimum if requested
    if central_minimum:
        alpha.append(0.0 + 0.0j)
        a.append(-1)
    
    # Convert to arrays
    alpha = np.asarray(alpha, dtype=complex)
    a = np.asarray(a, dtype=float)
    
    # Sort alpha increasingly and apply the same ordering to a
    sort_idx = np.argsort(alpha.real)
    alpha = alpha[sort_idx]
    a = a[sort_idx]
    
    # Normalize weights
    a = a / np.linalg.norm(a, 1)
    
    return alpha, a


####################################################################################
# 
#  Add section to select point sample for class of states
# 
# ##################################################################################

def select_alpha_cat(psi, xvec):
    
    W_x = qt.wigner(psi, xvec, 0)
    W_y = qt.wigner(psi, 0, xvec)

    max_ind_x = W_x.argmax()
    max_ind_y = W_y.argmax()
    min_ind_x = W_x.argmin()
    min_ind_y = W_y[0:max_ind_y].argmin()
    
    alpha = np.array(
        [
            xvec[min_ind_x] + 1.0j * xvec[min_ind_x],  # point I
            xvec[max_ind_x],  # point II
            -1.0j * xvec[max_ind_y],  # point III
            -xvec[max_ind_x],  # point IV
            1.0j * xvec[max_ind_y],  # point V
            -1.0j * xvec[min_ind_y],  # point VI
            1.0j * xvec[min_ind_y],  # point VII
        ]
    )
    a = np.array([-1, 1, 1, 1, 1, -1, -1])
    a = a / np.linalg.norm(a, 1)

    alpha = alpha / np.sqrt(2)  # rescaling to match the definition of the Wigner function

    return alpha, a


def select_alpha_gkp(W, xvec):
    
    max_ind = np.unravel_index(W.argmax(), W.shape)
    min_ind = np.unravel_index(W[0:max_ind[0], 0:max_ind[1]].argmin(), W[0:max_ind[0], 0:max_ind[1]].shape)

    alpha = np.array(
        [
            ( xvec[min_ind[1]] + 1.0j * xvec[max_ind[0]]),  # point I
            ( xvec[max_ind[1]] + 1.0j * xvec[max_ind[0]]),  # point II
            (-xvec[min_ind[1]] - 1.0j * xvec[min_ind[0]]),  # point III
            (-xvec[min_ind[1]] + 1.0j * xvec[max_ind[0]]),  # point IV
            (-xvec[min_ind[1]] + 1.0j * xvec[min_ind[0]]),  # point V
            ( xvec[min_ind[1]] - 1.0j * xvec[min_ind[0]]),  # point VI
        ]
    )
    a = np.array([1, 1, -1, 1, -1, -1])
    a = a / np.linalg.norm(a, 1)

    alpha = alpha / np.sqrt(2)  # rescaling to match the definition of the Wigner function

    return alpha, a


def wigner_x_axis_fock(n, x):
    """Wigner function W_n(x,0) (up to constant factor, chosen to align with qutip default). """
    return (1 / np.pi) * (-1) ** n * np.exp(-x ** 2) * sp.special.eval_laguerre(n, 2 * x ** 2)


def find_positive_root_wigner(n, x_max=5.0, num_points=10000):
    """
    Find the smallest positive root of Wigner function along x-axis for Fock state n.
    """
    xs = np.linspace(0, x_max, num_points)
    ys = wigner_x_axis_fock(n, xs)

    # Find intervals where sign changes
    for i in range(len(xs) - 1):
        if ys[i] == 0:
            return xs[i]
        if ys[i] * ys[i + 1] < 0:
            # Root bracket found
            return sp.optimize.brentq(lambda x: wigner_x_axis_fock(n, x), xs[i], xs[i + 1])

    raise ValueError("No root found in the specified range. Increase x_max.")


def find_extrema_wigner(n, x_max=5.0, num_points=20000):
    """
    Find minima and maxima of Wigner function along x-axis.
    
    Returns:
        maxima: list of (x, value)
        minima: list of (x, value)
    """
    xs = np.linspace(0, x_max, num_points)
    ys = wigner_x_axis_fock(n, xs)

    # First derivative (finite difference)
    dy = np.gradient(ys, xs)

    maxima = []
    minima = []

    for i in range(1, len(xs) - 1):
        # sign change in derivative
        if dy[i - 1] > 0 and dy[i] < 0:
            maxima.append((xs[i], ys[i]))
        elif dy[i - 1] < 0 and dy[i] > 0:
            minima.append((xs[i], ys[i]))

    return np.array(maxima), np.array(minima)


def select_alpha_fock(n, xvec, n_points=20000):

    alpha = [0]

    if n_points < np.max(xvec) / (xvec[1] - xvec[0]):
        n_points = int(np.max(xvec) / (xvec[1] - xvec[0]) + 0.5)

    maxima, minima = find_extrema_wigner(n=n, x_max=np.max(xvec), num_points=n_points)

    for i in range(len(maxima)):
        alpha.append(maxima[i, 0])
    
    for i in range(len(minima)):
        alpha.append(minima[i, 0])

    alpha.sort()
    alpha = np.array(alpha) / np.sqrt(2)

    if n % 2 == 0:
        a = [(-1) ** i for i in range(n + 1)]
    else:
        a = [(-1) ** i for i in range(1, n + 2)]

    a = np.array(a) / np.linalg.norm(a, 1)

    return alpha, a


def phase_displacement(n_points, alpha_radii, a_radii):

    alpha = []
    a_new = []

    for r_index in range(len(alpha_radii)):

        alpha.append(alpha_radii[r_index])
        a_new.append(a_radii[r_index])

        if alpha_radii[r_index]<0.001: continue #skip central extremum

        for i in range(1, n_points):

            alpha.append(alpha_radii[r_index]*np.exp(2.0j*np.pi*i/n_points))
            a_new.append(a_radii[r_index])

    alpha = np.array(alpha)
    a_new = np.array(a_new)
    a_new = a_new / np.linalg.norm(a_new, 1)

    return alpha, a_new


def random_phase_displacement(n_points, alpha_radii, a_radii):

    alpha = []
    a_new = []
    random_phases = np.random.rand(len(alpha_radii), n_points) * 2.0 * np.pi

    for r_index in range(len(alpha_radii)):

        if alpha_radii[r_index]<0.001: 

            alpha.append(alpha_radii[r_index])
            a_new.append(a_radii[r_index])
            continue #skip central extremum

        for i in range(n_points):

            alpha.append(alpha_radii[r_index]*np.exp(1j * random_phases[r_index, i]))
            a_new.append(a_radii[r_index])

    alpha = np.array(alpha)
    a_new = np.array(a_new)
    a_new = a_new / np.linalg.norm(a_new, 1)

    return alpha, a_new


def spiral_phase_displacement(n_points, alpha_radii, a_radii):

    alpha = []
    a_new = []
    n_points_total = n_points * (len(alpha_radii)-1) + 1
    phi = np.linspace(0, 2 * np.pi * n_points, n_points_total, endpoint=False)
    
    phi_index = 0
    for r_index in range(len(alpha_radii)):

        if alpha_radii[r_index]<0.001:
            alpha.append(alpha_radii[r_index] * np.exp(1.0j * phi[0]))
            a_new.append(a_radii[r_index])
            phi_index += 1
            continue  # skip central extremum
        
        for _ in range(n_points):
            alpha.append(alpha_radii[r_index] * np.exp(1.0j * phi[phi_index]))
            a_new.append(a_radii[r_index])
            phi_index += 1

    alpha = np.array(alpha)
    a_new = np.array(a_new)
    a_new = a_new / np.linalg.norm(a_new, 1)

    return alpha, a_new


def select_alpha_binomial(W, xvec):
    
    min_ind = np.unravel_index(W.argmin(), W.shape)
    max_ind = np.unravel_index(W.argmax(), W.shape)
    
    alpha = np.array([
        ( xvec[max_ind[0]] + 1.0j* xvec[max_ind[1]]),
        (-xvec[min_ind[0]] - 1.0j* xvec[min_ind[1]]),
        (-xvec[min_ind[0]] + 1.0j* xvec[min_ind[1]]), 
        ( xvec[min_ind[0]] + 1.0j* xvec[min_ind[1]]),  
        ( xvec[min_ind[0]] - 1.0j* xvec[min_ind[1]])])
    
    a = np.array([1,-1,-1,-1,-1])
    a = a / np.linalg.norm(a, 1)

    alpha = alpha / np.sqrt(2)  # rescaling to match the definition of the Wigner function
    
    return alpha, a


####################################################################################
# 
#  Add some useful testing and plotting functions
# 
# ##################################################################################

def test_point_selection(W, alpha, xvec):
    
    # inverse indexing of Wigner function to get the correct coordinates of the selected points!!!
    plt.figure()
    plt.plot(xvec, W[W.shape[0] // 2,:], label="Wigner function along x-axis")
    # plt.plot(xvec, W[:, W.shape[1]//2], label="Wigner function along y-axis")
    plt.legend()
    plt.show()
    
    alpha = alpha * np.sqrt(2)  # rescaling to match the definition of the Wigner function

    nrm = mpl.colors.Normalize(-W.max(), W.max())
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))
    plt_wigner = ax.contourf(xvec, xvec, W, 100, cmap=cm.RdBu, norm=nrm)

    for i in range(len(alpha)):
        x = alpha[i].real
        y = alpha[i].imag
        ax.scatter(x, y, color="k", marker="x", s=100)
        ax.annotate(str(i + 1), (x, y), textcoords="offset points", xytext=(10, 0), ha="center")
        # ax.annotate("{0:.2f}".format(W[indices[i][0], indices[i][1]]), (x, y), textcoords="offset points", xytext=(0, 10), ha="center")
        # ax.annotate("{0:.2f}".format(a[i]), (x, y), textcoords="offset points", xytext=(10, 0), ha="center")
        
    ax.set_title("Theoretical Wigner Function")
    fig.colorbar(plt_wigner, ax=ax)

    fig.tight_layout()
    plt.show()
    
    return


def plot_point_selection(W, alpha, xvec):
    
    alpha = alpha * np.sqrt(2)  # rescaling to match the definition of the Wigner function

    nrm = mpl.colors.Normalize(-W.max(), W.max())
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))
    plt_wigner = ax.contourf(xvec, xvec, W, 100, cmap=cm.RdBu, norm=nrm)

    for i in range(len(alpha)):
        x = alpha[i].real
        y = alpha[i].imag
        ax.scatter(x, y, color="k", marker="x", s=100)
        ax.annotate(str(i + 1), (x, y), textcoords="offset points", xytext=(10, 0), ha="center")
        # ax.annotate("{0:.2f}".format(W[indices[i][0], indices[i][1]]), (x, y), textcoords="offset points", xytext=(0, 10), ha="center")
        # ax.annotate("{0:.2f}".format(a[i]), (x, y), textcoords="offset points", xytext=(10, 0), ha="center")
        
    ax.set_title("Theoretical Wigner Function")
    fig.colorbar(plt_wigner, ax=ax)

    fig.tight_layout()
    plt.show()
    
    return


def test_measure_sample(psi, xvec, alpha, a, thresholds, n_samples=500):

    # run batch evaluation of thresholds for randomly displaced points
    n_truncate = np.shape(psi)[0]
    grid_spacing = xvec[1] - xvec[0]
    phase_space_limit = xvec[-1]
    r_displacement = np.random.normal(0, grid_spacing, size=(n_samples, len(alpha)))
    phi_displacement = np.random.uniform(0, np.pi, size=(n_samples, len(alpha)))
    random_displacement = r_displacement * np.exp(1j * phi_displacement)
    displaced_alpha_list = alpha + random_displacement

    witness_measurements = []
    for i in range(n_samples):

        witness = disp_parity(a, displaced_alpha_list[i], n_truncate)
        witness_measurements.append(np.abs((psi * witness).tr()))

    np.array(witness_measurements)

    # plot results for single check

    plt.figure()
    plt.plot(phase_space_limit, phase_space_limit, marker='.', color='white')
    plt.plot(-phase_space_limit, -phase_space_limit, marker='.', color='white')
    for i in range(len(alpha)):
        plt.scatter(displaced_alpha_list[:, i].real, displaced_alpha_list[:, i].imag, c=witness_measurements, cmap="viridis")
    plt.colorbar(label=r"$|\mathrm{Tr}[\psi W]|$")
    plt.xlabel(r"Re($\alpha$)")
    plt.ylabel(r"Im($\alpha$)")
    plt.title("Witness measurement values for displaced points")
    plt.show()

    total_displacement = np.sum(np.abs(r_displacement), axis=1)
    plt.figure()
    plt.scatter(total_displacement, witness_measurements, marker="o")
    for i in range(2, len(thresholds)):
        plt.fill_between(x=[0, np.max(total_displacement)],
                         y1=[thresholds[i - 1], thresholds[i - 1]],
                         y2=[thresholds[i], thresholds[i]],
                         alpha=0.2, label=f"k={i}")
        # plt.axhline(y=thresholds[i], color="black", linestyle="--")
    plt.xlabel(r"$\sum_{\alpha}|\alpha - \alpha_i|$")
    plt.ylabel(r"$\mathrm{Tr}[\psi W]$")
    plt.title("Witness measurement values vs. distance to original point")
    plt.legend()
    plt.show()


def plot_threshold_bounds(thresholds, min_value, max_value, x, colors):

    k_min = np.searchsorted(thresholds, min_value, side="right")
    k_max = np.searchsorted(thresholds, max_value, side="left")

    lower = min_value

    for i in range(k_min, k_max + 1):

        upper = thresholds[i] if i < len(thresholds) else max_value

        plt.fill_between(
            x,
            lower,
            upper,
            color=colors[i % len(colors)],
            alpha=0.25,
            label=f"$k={i+1}$"
        )

        lower = upper
    
    plt.margins(x=0, y=0)


def plot_confidence_bands(x, samples, color="k"):
    """
    samples: array of shape (n_sigma, n_realizations)
    """

    max_values = np.max(samples, axis=1)

    q10 = np.quantile(samples, 0.10, axis=1)
    q40 = np.quantile(samples, 0.40, axis=1)
    q100 = np.quantile(samples, 1.00, axis=1)

    # 90% interval
    plt.fill_between(
        x,
        q10,
        q100,
        color=color,
        alpha=0.20,
        label="90%"
    )

    # 60% interval
    plt.fill_between(
        x,
        q40,
        q100,
        color=color,
        alpha=0.40,
        label="60%"
    )

    plt.plot(x, max_values, color=color, lw=2, label="Max")

    return q10.min(), q100.max()


def plot_confidence_bands_copy(x, samples, color="k"):
    """
    samples: array of shape (n_sigma, n_realizations)
    """

    mean = np.mean(samples, axis=1)

    q05 = np.quantile(samples, 0.05, axis=1)
    q20 = np.quantile(samples, 0.20, axis=1)
    q80 = np.quantile(samples, 0.80, axis=1)
    q95 = np.quantile(samples, 0.95, axis=1)

    # 90% interval
    plt.fill_between(
        x,
        q05,
        q95,
        color=color,
        alpha=0.2,
        label="90%"
    )

    # 60% interval
    plt.fill_between(
        x,
        q20,
        q80,
        color=color,
        alpha=0.4,
        label="60%"
    )

    plt.plot(x, mean, color=color, lw=2, label="Mean")

    return q05.min(), q95.max()


####################################################################################
# 
#  Add some useful run and data handling functions
# 
# ##################################################################################

def compute_thresholds(alpha, a, k_min=0, k_max=3,n_attempts=100, output=True):

    threshold_k = []

    for k in range(k_min, k_max + 1):

        threshold = find_threshold(
            k,
            a,
            alpha,
            n_attempts
        )

        if output:
            print(f"k = {k}, threshold = {threshold}")

        threshold_k.append(threshold)

    return threshold_k


def compute_stellar_rank(alpha, a, psi, n_attempts=100, k_max=6):
    
    n_truncate = np.shape(psi)[0]
    witness = disp_parity(a, alpha, n_truncate)
    measure = np.abs((psi * witness).tr())
    print("Tr[psi W] = ", measure)
    print()
    
    stellar_rank = 0
    threshold_k = []
    
    for k in range(0, k_max + 1):
        temp_threshold_1 = 0
        for _ in range(n_attempts):
            temp_threshold_2 = find_threshold(k, a, alpha)
            if temp_threshold_1 < temp_threshold_2:
                temp_threshold_1 = temp_threshold_2
        print("k = {}, threshold = {}".format(k, temp_threshold_1))
        threshold_k.append(temp_threshold_1)

        if measure < temp_threshold_1:
            stellar_rank = k
            break
    
    return stellar_rank, np.array(threshold_k)


def evaluate_stellar_rank_old(witness, thresholds, k, psi):
    
    measure = np.abs((psi * witness).tr())
    
    stellar_rank = 0
    for i in range(len(k)):
        if measure < thresholds[i]:
            stellar_rank = k[i]
            break
    
    return stellar_rank


def evaluate_stellar_rank(witness, thresholds, k, psi):
    measure = np.abs((psi * witness).tr())

    idx = np.searchsorted(thresholds, measure, side='right')
    idx = min(idx, len(k) - 1)

    return k[idx]


def save_thresholds(file, alpha, a, thresholds, k_min=0, k_max=3):

    data_dict = {
        "alpha": alpha,
        "weights": a,
        "thresholds": thresholds,
        "k": np.arange(k_min, k_max + 1)
    }

    np.savez(file, **data_dict)

    return


def open_thresholds(file):

    data = np.load(file)
    alpha = data["alpha"]
    a = data["weights"]
    thresholds = data["thresholds"]
    k = data["k"]

    return alpha, a, thresholds, k


def measure_witness(psi, alpha, a, n_samples=1, sigma=0):

    n_truncate = np.shape(psi)[0]

    if sigma == 0:
        witness = disp_parity(a, alpha, n_truncate)
        witness_measurement = np.abs((psi * witness).tr())
        return witness_measurement, 0.0
    
    else:
        r_displacement = np.random.normal(0, sigma, size=(n_samples, len(alpha)))
        phi_displacement = np.random.uniform(0, np.pi, size=(n_samples, len(alpha)))
        random_displacement = r_displacement * np.exp(1j * phi_displacement)
        displaced_alpha = alpha + random_displacement
    
        witness_measurements = []
        for i in range(n_samples):
        
            witness = disp_parity(a, displaced_alpha[i], n_truncate)
            witness_measurements.append(np.abs((psi * witness).tr()))
    
        witness_measurements = np.array(witness_measurements)
    
        return np.mean(witness_measurements), np.std(witness_measurements)


def measure_witness_raw(psi, alpha, a, n_samples=50, sigma=0.01):

    n_truncate = np.shape(psi)[0]
    r_displacement = np.random.normal(0, sigma, size=(n_samples, len(alpha)))
    phi_displacement = np.random.uniform(0, np.pi, size=(n_samples, len(alpha)))
    random_displacement = r_displacement * np.exp(1j * phi_displacement)
    displaced_alpha = alpha + random_displacement

    witness_measurements = []
    for i in range(n_samples):

        witness = disp_parity(a, displaced_alpha[i], n_truncate)
        witness_measurements.append(np.abs((psi * witness).tr()))

    witness_measurements = np.array(witness_measurements)

    return witness_measurements



