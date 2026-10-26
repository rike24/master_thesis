import os, sys, inspect
import numpy as np
import qutip as qt

current_dir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir) 

from stellar_witness import *

# set parameters for hilbertspace and complex coordinate definition
n_trunc = 32    # even dimension
g = np.sqrt(2)  # set unit scaling factor hbar = 2 / g**2

# set output directory
cwd = os.getcwd()
out_dir = os.path.join(cwd, "data", "measure", "fock")
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

# define phase space grid sample
phase_space_limit = 3.7
precision = 6 / 1000 # to be consistent with
n_points = int(phase_space_limit/precision + 0.5)
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)

# set state to analyze
n_fock = 7
psi = qt.fock_dm(n_trunc, n_fock)
W = qt.wigner(psi, xvec, xvec)
alpha_radii, a_radii = select_alpha_fock(xvec=xvec, n=n_fock)
state_name = "fock" + str(n_fock)


# do random and spiraldisplacement of phase for radii
for n_phase in range(1, 4):

    print("--- analyzing points for random phases {0} ---".format(n_phase))

    filename_random = "thresholds_" + state_name + "_random1_" + str(n_phase) + ".npz"
    alpha, a = random_phase_displacement(n_points=n_phase, alpha_radii=alpha_radii, a_radii=a_radii) # random phase selection
    #filename_spiral = "thresholds_" + state_name + "_spiral_" + str(n_phase) + ".npz"
    #alpha, a = spiral_phase_displacement(n_points=n_phase, alpha_radii=alpha_radii, a_radii=a_radii) # spiral phase selection

    #plot_point_selection(W, alpha, xvec)

    thresholds = compute_thresholds(alpha, a, k_max=n_fock, n_attempts=200)
    print("writing thresholds to ", filename_random)
    save_thresholds(os.path.join(out_dir, filename_random), 
                alpha, 
                a, 
                thresholds, 
                k_min=0, 
                k_max=len(thresholds)-1)

    print()

