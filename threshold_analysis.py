import numpy as np
import qutip as qt

from stellar_witness import *

# set parameters for hilbertspace and complex coordinate definition
n_trunc = 32    # even dimension
g = np.sqrt(2)  # set unit scaling factor hbar = 2 / g**2

# handle file and directory paths
cwd = os.getcwd()
out_dir = os.path.join(cwd, "data", "figures")
in_dir  = os.path.join(cwd, "data", "measure")
if not os.path.exists(out_dir):
    os.makedirs(out_dir)
if not os.path.exists(in_dir):
    os.makedirs(in_dir)

# set state to analyze
psi = exp_cat_state(n_truncate=n_trunc, amplitude=3)
experimental_data = True

state_name = "cat3"
point_selection = [1,2,3,4,5]

point_str = "".join(map(str, point_selection))
name = state_name + "_" + point_str


# define phase space grid sample
phase_space_limit = 4
n_points = 2000
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)

print(os.path.join(in_dir, "thresholds_"+name+".npz"))

alpha, a, thresholds, k = open_thresholds(os.path.join(in_dir, "thresholds_"+name+".npz"))

evaluate_stellar_rank(alpha, a, thresholds, k, psi)


