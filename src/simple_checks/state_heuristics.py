import os, sys, inspect
import numpy as np
import qutip as qt
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

current_dir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir) 

from stellar_witness import *

# set parameters for hilbertspace and complex coordinate definition
n_trunc = 32    # even dimension
g = np.sqrt(2)  # set unit scaling factor hbar = 2 / g**2

# handle file and directory paths
cwd = os.getcwd()
plot_dir = os.path.join(cwd, "figures")
data_dir  = os.path.join(cwd, "data", "measure", "binomial")
if not os.path.exists(plot_dir):
    os.makedirs(plot_dir)
if not os.path.exists(data_dir):
    os.makedirs(data_dir)

file_names = os.listdir(data_dir)

# set state to analyze
n_fock = 7
psi = binomial_state(n_trunc, fock_states=(6,n_fock))

# define phase space grid sample
phase_space_limit = 3.7
precision = 6 / 1000 
n_points = int(phase_space_limit/precision + 0.5)
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)
#W = qt.wigner(psi, xvec, xvec, g=g)


# plot point set in batch and Wigner function 
W = qt.wigner(psi, xvec, xvec, g=g)


nrm = mpl.colors.Normalize(-W.max(), W.max())
fig, ax = plt.subplots(1, 1, figsize=(5, 4))
plt_wigner = ax.contourf(xvec, xvec, W, 100, cmap=cm.RdBu, norm=nrm)
#ax.set_title("Theoretical Wigner Function")
fig.colorbar(plt_wigner, ax=ax)
fig.tight_layout()
plt.show()
    
"""

data = {"thresholds": [], "n_alphas": [], "type": [], "stellar_rank": []}

for file_name in file_names:
    
    alpha, a, thresholds, k = open_thresholds(os.path.join(data_dir, file_name))
    witness = disp_parity(a, alpha, n_trunc)
    stellar_rank = evaluate_stellar_rank(witness, thresholds, k, psi)

    # check thresholds of saved data
    print(f"--- results for {file_name.split('_')[1]} with {file_name.split('_')[2]} sample and {file_name.split('_')[3][0]} points per radius ---")
    alpha, a, thresholds, k = open_thresholds(os.path.join(data_dir, file_name))
    for i in range(len(k)):
        print("k = {0}, threshold = {1:.4f}".format(k[i], thresholds[i]))
    print("theoretical measure = {0}".format(np.abs((psi * witness).tr())))
    print("stellar rank = {0}".format(stellar_rank))
    print()

    data["type"].append(file_name.split("_")[2])
    data["thresholds"].append(thresholds)
    data["n_alphas"].append(len(alpha))
    data["stellar_rank"].append(stellar_rank)

df = pd.DataFrame(data)

pivot = df.pivot(
    index="n_alphas",
    columns="type",
    values="stellar_rank"
)

ax = pivot.plot.bar(rot=0, color=["royalblue", "limegreen", "forestgreen", "orange"])

ax.set_xlabel("Number of points")
ax.set_ylabel("Stellar Rank")
ax.set_title("Stellar Rank of Fock state n=7")

plt.show()
"""

