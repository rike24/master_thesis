import os, sys, inspect
import numpy as np
import qutip as qt
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir) 

from stellar_witness import *

# set mode to run
run_normal_fock = False
run_pa_fock     = True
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

def compute_fock_pa(n_fock, n_trunc, xvec, out_dir, k_min=0, k_max=3, n_attempts=100):

    print("phase averaged thresholds for fock {}".format(n_fock))
    alpha_r, a = select_alpha_fock(n_fock, xvec)
    thresholds = compute_thresholds_pa(alpha_r, a, k_min=k_min, k_max=k_max, n_attempts=100)

    save_thresholds(os.path.join(out_dir, "thresholds_pa_fock{}".format(n_fock)), alpha_r, a, thresholds, k_min=k_min, k_max=k_max)
    alpha_r, a, thresholds, k = open_thresholds(os.path.join(out_dir, "thresholds_pa_fock{}.npz".format(n_fock)))
    witness = disp_parity(a, alpha_r, n_trunc)
    psi = qt.fock(n_trunc, n_fock)
    psi = qt.ket2dm(psi)
    
    #if witness.isherm: print("witness is hermitian")
    print("Tr[psi W]    = ", np.abs((psi * witness).tr()))
    print()
    

if run_pa_fock:

    phase_space_limit = 4.0
    n_points = 2000
    xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)

    """ 
    # read in data for the reconstructed density matrices and the corresponding fock states
    rho_2 = qt.Qobj(np.load(os.path.join(cwd, "data", "rho_reconstructed_fock2.npy"), allow_pickle=True))
    rho_1 = qt.Qobj(np.load(os.path.join(cwd, "data", "rho_reconstructed_fock1_61x61.npy"), allow_pickle=True))
    psi_1 = fock_1(n_trunc)
    psi_2 = fock_2(n_trunc)
        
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
    print() """

    compute_fock_pa(3, n_trunc, xvec, out_dir, k_min=0, k_max=3, n_attempts=100)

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
#              plot the phase averaged wigner function for cat 3
#
# #############################################################################################

if plot_wigner:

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


# #############################################################################################
#
#              analyzing the phase averaged witness operator for cat 3
#
# #############################################################################################

if run_pa_cat:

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

    print("phase averaged thresholds for cat 3")
    witness = disp_parity(a, alpha, n_trunc)
    print("Tr[psi W]    = ", np.abs((psi * witness).tr()))
    print("Tr[psi_pa W] = ", np.abs((psi_pa * witness).tr()))
    print()
    thresholds = compute_thresholds_pa(alpha, a, k_min=0, k_max=2, n_attempts=100)
    save_thresholds(os.path.join(out_dir, "thresholds_pa_cat3_1234.npy"), alpha, a, thresholds, k_min=0, k_max=2)
    

