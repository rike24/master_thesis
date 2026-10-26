import os, sys, inspect
import numpy as np

current_dir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir) 
from stellar_witness import *

# set parameters for hilbertspace and complex coordinate definition
n_trunc = 32    # even dimension
g = np.sqrt(2)  # set unit scaling factor hbar = 2 / g**2

# set output directory
cwd = os.getcwd()
out_dir = os.path.join(cwd, "data", "thresholds")
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

# set state to analyze
psi = exp_cat_state(n_trunc, amplitude=3)

# define phase space grid sample
phase_space_limit = 6
n_points = 1000
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)

# sample points in complex phase space for witness
alpha = select_alpha_cat(psi, xvec)
a = np.array([-1,1,1,1,1,-1,-1])
a = a / np.linalg.norm(a, 1)

# decide on small scale subset of points for descent witness
print("Calculating thresholds for witness with points I, III: ")
reduced_alpha_list = [alpha[0], alpha[2]]
reduced_a_list = [a[0], a[2]]
reduced_a_list = np.array(reduced_a_list) / np.linalg.norm(reduced_a_list, 1)
point_distance = np.abs(reduced_alpha_list[0] - reduced_alpha_list[1])
grid_spacing = xvec[1] - xvec[0]
print("Distance between points: ", point_distance)
print("Grid spacing of Wigner function: ", grid_spacing)

# run batch evaluation of thresholds for randomly displaced points
n_samples = 100
k_max = 4
r_displacement = np.random.uniform(0, 5*grid_spacing, size=(n_samples, 2))
phi_displacement = np.random.uniform(0, 2*np.pi, size=(n_samples, 2))
random_displacement = r_displacement * np.exp(1j * phi_displacement)

for i in range(n_samples):

    displaced_alpha_list = reduced_alpha_list + random_displacement[i]

    threshold_k = compute_thresholds(displaced_alpha_list, reduced_a_list, k_max=k_max, n_runs=200)

    save_thresholds(os.path.join(out_dir, f"thresholds_{i}.npz"), 
                    displaced_alpha_list, 
                    reduced_a_list, 
                    threshold_k, 
                    k_min=0, 
                    k_max=k_max)
    
    print("Run {}".format(i))

# compute witness value for original state and original points
threshold_k = compute_thresholds(reduced_alpha_list, reduced_a_list, k_max=k_max, n_runs=200)

save_thresholds(os.path.join(out_dir, f"thresholds.npz"), 
                reduced_alpha_list, 
                reduced_a_list, 
                threshold_k, 
                k_min=0, 
                k_max=k_max)



#witness = disp_parity(reduced_a_list, reduced_alpha_list, n_trunc)
#print("Tr[psi W] = ", np.abs((psi * witness).tr()))

#alpha, a, thresholds, k = open_thresholds(os.path.join(out_dir, "thresholds.npz"))




