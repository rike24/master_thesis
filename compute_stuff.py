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
#psi = GKP(mu=0,  Delta=0.35, n_max=15, n_truncate=n_trunc)
psi = exp_cat_state(n_truncate=n_trunc, amplitude=np.sqrt(2))

state_name = "catSqrt2"
point_selection = [1,2,4]
indices = np.array(point_selection) - 1

point_str = "".join(map(str, point_selection))
filename = "thresholds_" + state_name + "_" + point_str + ".npz"

# define phase space grid sample
phase_space_limit = 4
n_points = 2000
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)


# sample points in complex phase space for witness
if state_name[:3]=="gkp":
    W = qt.wigner(psi, xvec, xvec)
    alpha, a = select_alpha_gkp(W, xvec)
elif state_name[:3]=="cat":
    alpha, a = select_alpha_cat(psi, xvec)
else:
    print("Error: statename is not recognized.")
    exit()

# decide on small scale subset of points for descent witness
reduced_alpha_list = alpha[indices]
reduced_a_list = a[indices]
reduced_a_list = np.array(reduced_a_list) / np.linalg.norm(reduced_a_list, 1)

# compute witness value for original state and original points
thresholds = compute_thresholds(reduced_alpha_list, reduced_a_list, k_max=4, n_runs=200)
save_thresholds(os.path.join(out_dir, filename), 
                reduced_alpha_list, 
                reduced_a_list, 
                thresholds, 
                k_min=0, 
                k_max=4)


