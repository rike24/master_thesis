import numpy as np
import qutip as qt

from stellar_witness import *

# set parameters for hilbertspace and complex coordinate definition
n_trunc = 32    # even dimension
g = np.sqrt(2)  # set unit scaling factor hbar = 2 / g**2

# set output directory
cwd = os.getcwd()
out_dir = os.path.join(cwd, "data", "measure")
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

# set state to analyze
psi = GKP(mu=0,  Delta=0.35, n_max=15, n_truncate=n_trunc)

# define phase space grid sample
phase_space_limit = 4
n_points = 2000
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)
W = qt.wigner(psi, xvec, xvec)

# sample points in complex phase space for witness
alpha, a = select_alpha_gkp(W, xvec)

# decide on small scale subset of points for descent witness
reduced_alpha_list = alpha[1:4]
reduced_a_list = a[1:4]
reduced_a_list = np.array(reduced_a_list) / np.linalg.norm(reduced_a_list, 1)

# compute witness value for original state and original points
thresholds = compute_thresholds(reduced_alpha_list, reduced_a_list, k_max=4, n_runs=200)
save_thresholds(os.path.join(out_dir, f"thresholds_gkp035_234.npz"), 
                reduced_alpha_list, 
                reduced_a_list, 
                thresholds, 
                k_min=0, 
                k_max=4)


