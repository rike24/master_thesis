import numpy as np
import qutip as qt

from stellar_witness import *

n_trunc = 32    # even dimension
g = np.sqrt(2)  # set unit scaling factor hbar = 2 / g**2

cwd = os.getcwd()
out_dir = os.path.join(cwd, "data", "thresholds")
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

psi = exp_cat_state(n_trunc, amplitude=3)

phase_space_limit = 6
n_points = 1000
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)

W = qt.wigner(psi, xvec, xvec)

alpha = select_alpha_cat(psi, xvec)
a = np.array([-1,1,1,1,1,-1,-1])
a = a / np.linalg.norm(a, 1)

print("Thresholds for witness with points I, III: ")
reduced_alpha_list = [alpha[0], alpha[2]]
reduced_a_list = [a[0], a[2]]
reduced_a_list = np.array(reduced_a_list) / np.linalg.norm(reduced_a_list, 1)
threshold_k = compute_thresholds(reduced_alpha_list, reduced_a_list, k_max=5)
print()
witness = disp_parity(reduced_a_list, reduced_alpha_list, n_trunc)
print("Tr[psi W] = ", np.abs((psi * witness).tr()))

