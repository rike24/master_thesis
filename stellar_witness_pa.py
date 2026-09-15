# testing file 

import os
import numpy as np
import qutip as qt
import matplotlib.pyplot as plt

from scipy.signal import find_peaks
from stellar_witness import *

# set mode to run
run_normal_fock = False
run_pa_fock     = False
run_pa_cat      = False
plot_wigner     = False

n_trunc = 32    # even dimension
g = np.sqrt(2)  # set unit scaling factor hbar = 2 / g**2

# manage file handling
cwd = os.getcwd()
out_dir  = os.path.join(cwd, "data", "measure", "phase_average")
if not os.path.exists(out_dir):
    os.makedirs(out_dir)


# #############################################################################################
#
#              define functions for phase-averaged witness
#
# #############################################################################################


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


# #############################################################################################
#
#              run threshold optimization for fock 1 and 2 as in preprint
#
# #############################################################################################

if run_normal_fock:
    
    # read in data for the reconstructed density matrices and the corresponding fock states
    rho_2 = qt.Qobj(np.load(os.path.join(cwd, "data", "rho_reconstructed_fock2.npy"), allow_pickle=True))
    rho_1 = qt.Qobj(np.load(os.path.join(cwd, "data", "rho_reconstructed_fock1_61x61.npy"), allow_pickle=True))
    psi_1 = fock_1(n_trunc)
    psi_2 = fock_2(n_trunc)
            
    phase_space_limit = 4.0
    n_points = 2000
    xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)
        
    alpha_r1, a1 = select_alpha_fock(1, xvec)

    alpha = np.array(
        [
            0,
            2 * (-0.8798798798798799),
            2 * (0.8798798798798799),
            0.8798798798798799,
            -0.8798798798798799,
            0.8798798798798799j,
            -0.8798798798798799j,
        ]
    )
    a = np.array([1, 1, 1, -1, -1, -1, 0])
    a = a / np.linalg.norm(a, 1)

    print("conventional thresholds for fock 1")
    compute_thresholds(alpha_r1, a1, k_max=1, n_attempts=200)
    witness = disp_parity(a1, alpha_r1, n_trunc)
    print("Tr[psi W] = ", np.abs((psi_1 * witness).tr()))
    print("Tr[rho W] = ", np.abs((rho_1 * witness).tr()))
    print()
    print("conventional thresholds for fock 2")
    compute_thresholds(alpha, a, k_max=2, n_attempts=200)
    witness = disp_parity(a, alpha, n_trunc)
    print("Tr[psi W] = ", np.abs((psi_1 * witness).tr()))
    print("Tr[rho W] = ", np.abs((rho_1 * witness).tr()))
    print()


# #############################################################################################
#
#              analyzing the phase averaged witness operator for fock states
#
# #############################################################################################

if run_pa_fock:
    
    # read in data for the reconstructed density matrices and the corresponding fock states
    rho_2 = qt.Qobj(np.load(os.path.join(cwd, "data", "rho_reconstructed_fock2.npy"), allow_pickle=True))
    rho_1 = qt.Qobj(np.load(os.path.join(cwd, "data", "rho_reconstructed_fock1_61x61.npy"), allow_pickle=True))
    psi_1 = fock_1(n_trunc)
    psi_2 = fock_2(n_trunc)
            
    phase_space_limit = 4.0
    n_points = 2000
    xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)
        
    alpha_r1, a1 = select_alpha_fock(1, xvec)
    alpha_r2, a2 = select_alpha_fock(2, xvec)

    print("phase averaged thresholds for fock 1")
    thresholds = compute_thresholds_pa(alpha_r1, a1, k_min=0, k_max=1, n_attempts=100)
    save_thresholds(os.path.join(out_dir, "thresholds_pa_fock1.npy"), alpha_r1, a1, thresholds, k_min=0, k_max=1)
    witness = disp_parity(a1, alpha_r1, n_trunc)
    rho_1_pa = phase_average(rho_1)
    #if witness.isherm: print("witness is hermitian")
    print("Tr[psi W]    = ", np.abs((psi_1 * witness).tr()))
    print("Tr[rho W]    = ", np.abs((rho_1 * witness).tr()))
    print("Tr[rho_pa W] = ", np.abs((rho_1_pa * witness).tr()))
    print()

    print("phase averaged thresholds for fock 2")
    thresholds = compute_thresholds_pa(alpha_r2, a2, k_min=0, k_max=2, n_attempts=100)
    save_thresholds(os.path.join(out_dir, "thresholds_pa_fock2.npy"), alpha_r2, a2, thresholds, k_min=0, k_max=2)
    witness = disp_parity(a2, alpha_r2, n_trunc)
    rho_2_pa = phase_average(rho_2)
    #if witness.isherm: print("witness is hermitian")
    print("Tr[psi W]    = ", np.abs((psi_2 * witness).tr()))
    print("Tr[rho W]    = ", np.abs((rho_2 * witness).tr()))
    print("Tr[rho_pa W] = ", np.abs((rho_2_pa * witness).tr()))
    print()

    print("phase averaged thresholds for fock 7")
    alpha_r, a = select_alpha_fock(7, xvec)
    #thresholds = compute_thresholds_pa(alpha_r, a, k_min=0, k_max=7, n_attempts=100)
    #save_thresholds(os.path.join(out_dir, "thresholds_pa_fock7"), alpha_r, a, thresholds, k_min=0, k_max=7)
    alpha_r, a, thresholds, k = open_thresholds(os.path.join(out_dir, "thresholds_pa_fock7.npz"))
    witness = disp_parity(a, alpha_r, n_trunc)
    psi = qt.fock(n_trunc, 7)
    psi = qt.ket2dm(psi)

    #if witness.isherm: print("witness is hermitian")
    print("Tr[psi W]    = ", np.abs((psi * witness).tr()))
    print()


# #############################################################################################
#
#              analyzing the phase averaged witness operator for cat 3
#
# #############################################################################################

# Create an exponential cat state
psi = exp_cat_state(n_truncate=32, amplitude=3)
psi_pa = phase_average(psi)

phase_space_limit = 6
n_points = 6000
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)

alpha, a = select_alpha_pa(psi_pa, xvec)
indices = [0,1,2,3]
alpha = alpha[indices]
a = a[indices]
a = a / np.linalg.norm(a, 1)


if plot_wigner:
    
    # manage file handling
    plot_dir  = os.path.join(cwd, "figures", "wigner_functions")
    if not os.path.exists(plot_dir):
        os.makedirs(plot_dir)
        
    # Plot wigner functions for presentation and report
    fig = plt.figure(figsize=(8, 6), frameon=False)
    ax = fig.add_subplot(1, 1, 1)
    qt.plot_wigner(psi, fig=fig, ax=ax, cmap="RdBu", colorbar=True)
    plt.savefig(os.path.join(plot_dir, "wigner_cat_3.pdf"))

    fig = plt.figure(figsize=(8, 6), frameon=False)
    ax = fig.add_subplot(1, 1, 1)
    qt.plot_wigner(psi_pa, fig=fig, ax=ax, cmap="RdBu", colorbar=True)
    ax.plot(np.real(alpha), np.imag(alpha), linestyle='', marker='x', color='k')
    plt.savefig(os.path.join(plot_dir, "wigner_cat_3_pa.pdf"))
    plt.show()

if run_pa_cat:

    print("phase averaged thresholds for cat 3")
    witness = disp_parity(a, alpha, n_trunc)
    print("Tr[psi W]    = ", np.abs((psi * witness).tr()))
    print("Tr[psi_pa W] = ", np.abs((psi_pa * witness).tr()))
    print()
    thresholds = compute_thresholds_pa(alpha, a, k_min=0, k_max=2, n_attempts=100)
    save_thresholds(os.path.join(out_dir, "thresholds_pa_cat3_1234.npy"), alpha, a, thresholds, k_min=0, k_max=2)
    

