# testing file 

import math
import cmath
import numpy as np
import qutip as qt
import scipy as sp
import random as rnd
from scipy.special import gammaln


MAX_N = 100

FACTORIAL = np.array([math.factorial(i) for i in range(MAX_N + 1)], dtype=float)
SQRT_FACTORIAL = np.sqrt(FACTORIAL)
LOG_FACT = gammaln(np.arange(MAX_N+2))
print("Precomputed factorials, square roots and ln of factorials up to MAX_N = ", MAX_N)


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
    
    for n in range(n_truncate):

        if isinstance(alpha_r, (list, np.ndarray)) and isinstance(a, (list, np.ndarray)):

            for j in range(len(a)):

                witness_diagonal[n] += a[j] * (-1)**n * np.exp(-2*alpha_r[j]**2) * sp.special.eval_laguerre(n, 4*alpha_r[j]**2)

        else: # for one point selection, alpha_r and a are scalars
            witness_diagonal[n] = a * (-1)**n * np.exp(-2*alpha_r**2) * sp.special.eval_laguerre(n, 4*alpha_r**2)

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

    witness_matrix = np.zeros((n_truncate, n_truncate))

    witness_diagonal = witness_phase_avg_diagonal(n_truncate, a, alpha_r)

    np.fill_diagonal(witness_matrix, witness_diagonal)

    return qt.Qobj(witness_matrix)


def phys_hermite(n, x): # This is the latered definition
    """Physicist's Hermite polynomial H_n(x), complex-safe."""

    if n == 0:
        return 1.0 + 0j
    if n == 1:
        return 2.0 * x

    H_nm1 = 1.0 + 0j # H_{n-1}(x)
    H_n = 2.0 * x # H_n(x)

    for k in range(1, n):
        H_np1 = 2.0 * x * H_n - 2.0 * k * H_nm1 # H_{n+1}(x)=2xH_n(x)-2nH_{n-1}(x)
        H_nm1, H_n = H_n, H_np1

    return H_n


def get_hermite_polynomials(max_order, x):
    """
    Calculate the physics's Hermite polynomial H_n(x), complex-safe..

    Parameters:
    max_order (int): The maximum order of the Hermite polynomial.
    x (complex float or ndarray): The point(s) at which to evaluate the polynomial.

    Returns:
    (complex ndarray): The values of the Hermite polynomial H_n(x) at the specified point.
                       For n=0,...max_order.
    """

    H = np.empty(max_order + 1, dtype=complex)

    H[0] = 1.0 + 0j
    
    if max_order > 0:
        H[1] = 2.0 * x

    for n in range(1, max_order):
        H[n+1] = 2.0 * x * H[n] - 2.0 * n * H[n-1] # H_{n+1}(x)=2xH_n(x)-2nH_{n-1}(x)    

    return H


def gds_element(l, n, mu, nu, gamma, Hn, Hl):
    """
    Calculate element of generalized displaced squeezed state, with real squeezing
    and complex displacement. Eq. 26 in Fiurasek.
    
    Parameters:
    l (int): matrix index, bra number state of projection.
    n (int): matrix index, ket number state of generalized state.
    mu (float): cosh(r) with real squeezing parameter r.
    nu (float): sinh(r) with real squeezing parameter r.
    gamma (complex float): Complex displacement parameter.
    Hn (ndarray): Precomputed Hermite polynomial values for n.
    Hl (ndarray): Precomputed Hermite polynomial values for l.
    
    Returns:
    float: matrix element of <l|D(gamma)S(r)|n>
    """

    gds_sum = 0
    for j in range(min(l,n)+1):

        gds_sum += (
            2**j * 1.0j**(l-j) * nu**(-j)
            *Hn[n-j]
            *Hl[l-j]
            / (FACTORIAL[j]*FACTORIAL[n-j]*FACTORIAL[l-j])
        )
    
    prefactor = (
        SQRT_FACTORIAL[l]
        *SQRT_FACTORIAL[n]
        / np.sqrt(mu)
        *np.emath.sqrt(nu/(2*mu))**(l+n)
        *np.exp(-np.abs(gamma)**2/2 + nu*np.conjugate(gamma)**2/(2*mu))
    )

    gds_element = prefactor*gds_sum
    
    return gds_element


def gaussian_fock_basis(l, n, mu, nu, gamma, Hn, Hl):
    """
    Calculate element of generalized displaced squeezed state, with real squeezing
    and complex displacement. Eq. 26 in Fiurasek.
    
    Parameters:
    l (int): matrix index, bra number state of projection.
    n (int): matrix index, ket number state of generalized state.
    mu (float): cosh(r) with real squeezing parameter r.
    nu (float): sinh(r) with real squeezing parameter r.
    gamma (complex float): Complex displacement parameter.
    Hn (ndarray): Precomputed Hermite polynomial values for n.
    Hl (ndarray): Precomputed Hermite polynomial values for l.
    
    Returns:
    float: matrix element of <l|D(gamma)S(r)|n>
    """

    if np.isclose(nu, 0.0):
        raise ValueError("Formula is singular for nu = 0 (r = 0).")

    gamma = complex(gamma)

    # -----------------------------
    # Overall phase
    # -----------------------------
    # pre_phases = np.exp(-1j*k*theta + 1j*m*phi)

    # -----------------------------
    # Logarithm of the real prefactor
    # sqrt(k! m! / mu)
    # * (nu/(2mu))^((k+m)/2)
    # -----------------------------
    log_prefactor = (
        0.5 * (LOG_FACT[l+1] + LOG_FACT[n+1])
        - 0.5 * np.log(mu)
        + 0.5 * (l+n) * (np.log(nu)-np.log((2*mu)))
    )

    # Exponential factor (already complex)
    exp_factor = cmath.exp(
        -0.5 * abs(gamma)**2
        + (nu/(2*mu)) * np.conjugate(gamma)**2
    )

    prefactor = np.exp(log_prefactor) * exp_factor

    # -----------------------------
    # Sum
    # -----------------------------
    total = 0.0 + 0.0j

    for j in range(min(l, n) + 1):

        log_coeff = (
            j*np.log(2.0)
            - j*np.log(nu)
            - LOG_FACT[j+1]
            - LOG_FACT[n-j+1]
            - LOG_FACT[l-j+1]
        )

        coeff = (1j)**(l-j) * np.exp(log_coeff)

        total += coeff * Hl[l-j] * Hn[n-j]

    return prefactor * total


def gds_matrix(k, n_fock, mu, nu, gamma, Hn, Hl):
    """
    Calculate matrix of generalized displaced squeezed state, with real squeezing
    and complex displacement.
    
    Parameters:
    k (int):      matrix index, bra number state of projection.
    n_fock (int): the number of the fock state to comepute general displaced squeezed state.
    mu (float): cosh(r) with real squeezing parameter r.
    nu (float): sinh(r) with real squeezing parameter r.
    gamma (complex float): Complex displacement parameter.
    Hn (ndarray): Precomputed Hermite polynomial values for n.
    Hl (ndarray): Precomputed Hermite polynomial values for l.

    Returns:
    (k+1, k+1) ndarray: matrix expression of <l'|D(gamma)S(r)|n><n|D*(gamma)S*(r)|l> for l,l' = 0,1,...,k
    """
    
    gds = np.zeros((k+1, n_fock), dtype=complex)

    for l in range(k+1):

        for n in range(n_fock):

            gds[l,n] = gaussian_fock_basis(l, n, mu, nu, gamma, Hn, Hl)
    
    gds_matrix = np.dot(gds, gds.T.conj())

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
    # rename the optimization parameters for clarity
    r = opt_p[0]
    gamma = opt_p[1] + 1.0j * opt_p[2]
    
    # precompute additional terms for efficiency
    mu = np.cosh(r)
    nu = np.sinh(r)

    # precompute the Hermite polynomials 
    sqrt_term1 = cmath.sqrt(2*mu*nu)
    sqrt_term2 = 1j*cmath.sqrt(2*mu*nu)

    arg1 = -np.conjugate(gamma) / sqrt_term1
    arg2 = (mu*gamma - nu*np.conjugate(gamma)) / sqrt_term2
    
    Hn = get_hermite_polynomials(n_truncate, arg1)
    Hl = get_hermite_polynomials(k, arg2)

    # compute the optimization matrix
    pha_opt_matrix = np.zeros((k+1, k+1), dtype=complex)

    witness_diagonal = witness_phase_avg_diagonal(n_truncate, a, alpha_r)

    for n in range(n_truncate):
        pha_opt_matrix += gds_matrix(k, n, mu, nu, gamma, Hn, Hl) * witness_diagonal[n]
    
    return pha_opt_matrix


def phase_avg_opt_matrix_cumsum(opt_p, k, n_truncate, a, alpha_r, previous_sum=None, previous_n=0):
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
    # rename the optimization parameters for clarity
    r = opt_p[0]
    gamma = opt_p[1] + 1.0j * opt_p[2]
    
    # precompute additional terms for efficiency
    mu = np.cosh(r)
    nu = np.sinh(r)

    # precompute the Hermite polynomials 
    sqrt_term1 = cmath.sqrt(2*mu*nu)
    sqrt_term2 = 1j*cmath.sqrt(2*mu*nu)

    arg1 = -np.conjugate(gamma) / sqrt_term1
    arg2 = (mu*gamma - nu*np.conjugate(gamma)) / sqrt_term2
    
    Hn = get_hermite_polynomials(n_truncate, arg1)
    Hl = get_hermite_polynomials(k, arg2)

    # compute the optimization matrix
    if previous_sum is None:
        pha_opt_matrix = np.zeros((k+1, k+1), dtype=complex)
    else:
        pha_opt_matrix = previous_sum

    witness_diagonal = witness_phase_avg_diagonal(n_truncate, a, alpha_r)

    for n in range(previous_n, n_truncate):
        pha_opt_matrix += gds_matrix(k, n, mu, nu, gamma, Hn, Hl) * witness_diagonal[n]
    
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

    #if not np.isreal(max_eig):
    #    #print("Warning: Maximum eigenvalue is not real. Returning the real part.") # seems to be the general case?
    #    max_eig = np.real(max_eig)
    
    return -1*np.real(max_eig)


def find_threshold_phase_avg(k, n_truncate, a, alpha_r, n_attempts=10): 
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
                rnd.uniform(0, 2)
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
                args=(k, n_truncate, a, alpha_r),
                method='BFGS'
            )

            if not np.all(np.isfinite(result2.x)):
                continue

            threshold = -phase_avg_opt_eig(result2.x, k, n_truncate, a, alpha_r)

            if not np.isfinite(threshold):
                continue

            if best_threshold is None or threshold > best_threshold:
                best_threshold = threshold

        except Exception:
            continue

    if best_threshold is None:
        raise RuntimeError(
            f"No successful optimization found for k={k}, n_truncate={n_truncate}, a={a}, alpha={alpha_r}"
        )

    return best_threshold


def compute_phase_avg_thresholds(n_truncate, a, alpha_r, k_min=0, k_max=3, n_attempts=100, output=True):
    """
    Compute the thresholds for the phase averaged witness operator for a range of k values.

    Parameters:
    n_truncate (int):           the truncation level of the Hilbert space, effectively the sum truncation for
                                the phase symmetric witness operator.
    a (ndarray, float):         Weights for the point selection.
    alpha_r (ndarray, float):   Radii of point selection.
    k_min (int):                minimum stellar rank threshold number.
    k_max (int):                maximum stellar rank threshold number.
    n_attempts (int):           number of optimization attempts to find the threshold for each k.
    output (bool):              if True, print the thresholds for each k.
    
    Returns:
    (list of float): the thresholds k for the phase averaged witness operator.
    """

    print(f"Computing thresholds for k in range [{k_min}, {k_max}] with n_truncate={n_truncate}, a={a}, alpha_r={alpha_r}")

    threshold_k = []

    for k in range(k_min, k_max + 1):

        threshold = find_threshold_phase_avg(
            k,
            n_truncate,
            a,
            alpha_r,
            n_attempts
        )

        if output:
            print(f"k = {k}, threshold = {threshold}")

        threshold_k.append(threshold)

    print()

    return threshold_k


def save_thresholds_phase_avg(file, n_truncate, a, alpha_r, thresholds, k_min=0, k_max=3):

    data_dict = {
        "weights": a,
        "alpha_r": alpha_r,
        "thresholds": thresholds,
        "k": np.arange(k_min, k_max + 1),
        "n_truncate": n_truncate
    }

    np.savez(file, **data_dict)

    return


def open_thresholds_phase_avg(file):

    data = np.load(file)

    thresholds = data["thresholds"]
    k = data["k"]
    n_truncate = data["n_truncate"]
    a = data["weights"]
    alpha_r = data["alpha_r"]

    return thresholds, k, n_truncate, a, alpha_r 


