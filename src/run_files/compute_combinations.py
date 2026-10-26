import os, sys, inspect
import numpy as np
import qutip as qt
from itertools import combinations

current_dir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir) 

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
psi = exp_cat_state(n_truncate=n_trunc, amplitude=3)
state_name = "cat3"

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

for n_points in range(2, len(alpha) + 1):

    for indices in list(combinations(np.arange(0,len(alpha)), n_points)):

        indices = np.array(indices)
        point_str = "".join(map(str, indices+1))
        filename = "thresholds_" + state_name + "_" + point_str + ".npz"
        print("--- analyzing points {0} ---".format(", ".join(point_str)))

        # decide on small scale subset of points for descent witness
        reduced_alpha_list = alpha[indices]
        reduced_a_list = a[indices]
        reduced_a_list = np.array(reduced_a_list) / np.linalg.norm(reduced_a_list, 1)

        # compute witness value for original state and original points
        try:
            thresholds = compute_thresholds(reduced_alpha_list, reduced_a_list, k_max=4, n_runs=200)
            print("writing thresholds to ", filename)
            save_thresholds(os.path.join(out_dir, filename), 
                        reduced_alpha_list, 
                        reduced_a_list, 
                        thresholds, 
                        k_min=0, 
                        k_max=4)
        except Exception as e:
            print(f"Error occurred while computing thresholds for points {point_str}: {e}")
            continue
        
        print()


