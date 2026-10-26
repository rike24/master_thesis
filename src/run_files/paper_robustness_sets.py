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
out_dir = os.path.join(cwd, "data", "paper", "thresholds")
in_dir  = os.path.join(cwd, "data")
if not os.path.exists(out_dir):
    os.makedirs(out_dir)
    
# read in experimental state data
rho_gkp = qt.Qobj(np.load(os.path.join(in_dir, "rho_reconstructed_GKP.npy"), allow_pickle=True))
rho_cat = qt.Qobj(np.load(os.path.join(in_dir, "rho_reconstructed_cat.npy"), allow_pickle=True))
rho_bin = qt.Qobj(np.load(os.path.join(in_dir, "rho_reconstructed_binomial.npy"), allow_pickle=True))

# set state to analyze
psi_gkp = GKP(mu=0,  Delta=0.35, n_max=15, n_truncate=n_trunc)
psi_cat = exp_cat_state(n_truncate=n_trunc, amplitude=np.sqrt(2))
psi_bin = binomial_state(n_truncate=n_trunc)

# define phase space grid sample
phase_space_limit = 4
n_points = 2000
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)

# compute wigner fct of theoretical states
W_gkp = qt.wigner(psi_gkp, xvec, xvec)
W_cat = qt.wigner(psi_cat, xvec, xvec)
W_bin = qt.wigner(psi_bin, xvec, xvec)

# sample points in complex phase space for witness
alpha_gkp, a_gkp = select_alpha_gkp(W_gkp, xvec)
alpha_cat, a_cat = select_alpha_cat(psi_cat, xvec)
alpha_bin, a_bin = select_alpha_binomial(W_bin, xvec)

# decide on small scale subset of points for descent witness
indices_gkp = [0,1,2,3,4]
indices_cat = [0,1,2,3,4]
indices_bin = [0,1,2,3,4]

reduced_alpha_gkp = alpha_gkp[indices_gkp]
reduced_alpha_cat = alpha_cat[indices_cat]
reduced_alpha_bin = alpha_bin[indices_bin]

reduced_a_gkp = a_gkp[indices_gkp]
reduced_a_cat = a_cat[indices_cat]
reduced_a_bin = a_bin[indices_bin]

reduced_a_gkp = np.array(reduced_a_gkp) / np.linalg.norm(reduced_a_gkp, 1)
reduced_a_cat = np.array(reduced_a_cat) / np.linalg.norm(reduced_a_cat, 1)
reduced_a_bin = np.array(reduced_a_bin) / np.linalg.norm(reduced_a_bin, 1)

# compute and save thresholds 
filename_gkp = "thresholds_gkp_12345.npz"
filename_cat = "thresholds_cat_12345.npz"
filename_bin = "thresholds_bin_12345.npz"

print("--- analyzing points for gkp ---")
#plot_point_selection(W_gkp, reduced_alpha_gkp, xvec)
thresholds = compute_thresholds(reduced_alpha_gkp, reduced_a_gkp, k_max=6, n_attempts=200)
print("writing thresholds to ", filename_gkp)
save_thresholds(os.path.join(out_dir, filename_gkp), 
            reduced_alpha_gkp, 
            reduced_a_gkp, 
            thresholds, 
            k_min=0, 
            k_max=len(thresholds)-1)
print()

print("--- analyzing points for cat ---")
#plot_point_selection(W_gkp, reduced_alpha_cat, xvec)
thresholds = compute_thresholds(reduced_alpha_cat, reduced_a_cat, k_max=6, n_attempts=200)
print("writing thresholds to ", filename_cat)
save_thresholds(os.path.join(out_dir, filename_cat), 
            reduced_alpha_cat, 
            reduced_a_cat, 
            thresholds, 
            k_min=0, 
            k_max=len(thresholds)-1)
print()

print("--- analyzing points for binomial ---")
#plot_point_selection(W_gkp, reduced_alpha_bin, xvec)
thresholds = compute_thresholds(reduced_alpha_bin, reduced_a_bin, k_max=4, n_attempts=1000)
print("writing thresholds to ", filename_bin)
save_thresholds(os.path.join(out_dir, filename_bin), 
            reduced_alpha_bin, 
            reduced_a_bin, 
            thresholds, 
            k_min=0, 
            k_max=len(thresholds)-1)
print()


