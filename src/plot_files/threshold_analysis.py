import os, sys, inspect
import numpy as np
import qutip as qt
import matplotlib.pyplot as plt
from os import listdir
from os.path import isfile, join

current_dir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from stellar_witness import *

# set parameters for hilbertspace and complex coordinate definition
n_trunc = 32    # even dimension
g = np.sqrt(2)  # set unit scaling factor hbar = 2 / g**2

# handle file and directory paths
cwd = os.getcwd()
out_dir = os.path.join(cwd, "data", "figures")
in_dir  = os.path.join(cwd, "data", "measure", "fock")
if not os.path.exists(out_dir):
    os.makedirs(out_dir)
if not os.path.exists(in_dir):
    os.makedirs(in_dir)

# set state to analyze
psi = qt.fock_dm(n_trunc, 7)
state_name = "fock7"

# define phase space grid sample
phase_space_limit = 4
n_points = 2000
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)

file_names = [f for f in listdir(in_dir) if isfile(join(in_dir, f)) and f.startswith("thresholds_"+state_name)]
print(file_names)

stellar_ranks = []
for i in range(len(file_names)):
    alpha, a, thresholds, k = open_thresholds(os.path.join(in_dir, file_names[i]))
    witness = disp_parity(a, alpha, n_trunc)
    stellar_rank = evaluate_stellar_rank_old(witness, thresholds, k, psi)
    stellar_ranks.append(stellar_rank)

print(max(stellar_ranks))
print(stellar_ranks)

plt.figure()
plt.hist(stellar_ranks, bins=np.arange(0, max(stellar_ranks)+1)-0.5, density=False)
plt.xlabel("Stellar rank")
plt.ylabel("Frequency")
plt.title("Stellar rank distribution for state {}".format(state_name))
plt.savefig("stellar_rank_histogram_{}.pdf".format(state_name))
plt.savefig(os.path.join(out_dir, "stellar_rank_histogram_{}.png".format(state_name)))
plt.show()



psi = exp_cat_state(n_truncate=n_trunc, amplitude=np.sqrt(2))
state_name = "catSqrt2"

file_names = [f for f in listdir(in_dir) if isfile(join(in_dir, f)) and f.startswith("thresholds_"+state_name)]

stellar_ranks = []
for i in range(len(file_names)):
    alpha, a, thresholds, k = open_thresholds(os.path.join(in_dir, file_names[i]))
    witness = disp_parity(a, alpha, n_trunc)
    stellar_rank = evaluate_stellar_rank(witness, thresholds, k, psi)
    stellar_ranks.append(stellar_rank)

plt.figure()
plt.hist(stellar_ranks, bins=np.arange(0, max(stellar_ranks)+1)-0.5, density=False)
plt.xlabel("Stellar rank")
plt.ylabel("Frequency")
plt.title("Stellar rank distribution for state {}".format(state_name))
plt.savefig(os.path.join(out_dir, "stellar_rank_histogram_{}.png".format(state_name)))
plt.show()

