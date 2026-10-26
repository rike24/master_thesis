import os, sys, inspect
import numpy as np
import pandas as pd
import qutip as qt
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir) 

from stellar_witness import *

# set parameters for hilbertspace and complex coordinate definition
n_trunc = 32    # even dimension
g = np.sqrt(2)  # set unit scaling factor hbar = 2 / g**2

# handle file and directory paths
cwd = os.getcwd()
out_dir = os.path.join(cwd, "figures")
in_dir  = os.path.join(cwd, "data", "measure", "fock")
if not os.path.exists(out_dir):
    os.makedirs(out_dir)
if not os.path.exists(in_dir):
    os.makedirs(in_dir)

file_names = os.listdir(in_dir)

# set state to analyze
n_fock = 7
psi = qt.fock_dm(n_trunc, n_fock)

# define phase space grid sample
phase_space_limit = 3.7
precision = 6 / 1000 
n_points = int(phase_space_limit/precision + 0.5)
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)
#W = qt.wigner(psi, xvec, xvec, g=g)

"""
# plot point set in batch and Wigner function 
W = qt.wigner(psi, xvec, xvec, g=g)

for file_name in file_names:
    
    alpha, a, thresholds, k = open_thresholds(os.path.join(in_dir, file_name))

    alpha = alpha * np.sqrt(2)  # rescaling to match the definition of the Wigner function

    nrm = mpl.colors.Normalize(-W.max(), W.max())
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))
    plt_wigner = ax.contourf(xvec, xvec, W, 100, cmap=cm.RdBu, norm=nrm)

    for i in range(len(alpha)):
        x = alpha[i].real
        y = alpha[i].imag
        ax.scatter(x, y, color="k", marker="x", s=100)
        ax.annotate(str(i + 1), (x, y), textcoords="offset points", xytext=(10, 0), ha="center")
        # ax.annotate("{0:.2f}".format(W[indices[i][0], indices[i][1]]), (x, y), textcoords="offset points", xytext=(0, 10), ha="center")
        # ax.annotate("{0:.2f}".format(a[i]), (x, y), textcoords="offset points", xytext=(10, 0), ha="center")
        
    #ax.set_title("Theoretical Wigner Function")
    fig.colorbar(plt_wigner, ax=ax)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "wigner"+file_name[10:-4]+".pdf"))
    #plt.show()
"""

data = {"thresholds": [], "n_alphas": [], "type": [], "stellar_rank": []}

for file_name in file_names:
    
    alpha, a, thresholds, k = open_thresholds(os.path.join(in_dir, file_name))
    witness = disp_parity(a, alpha, n_trunc)
    stellar_rank = evaluate_stellar_rank(witness, thresholds, k, psi)

    # check thresholds of saved data
    print(f"--- results for {file_name.split('_')[1]} with {file_name.split('_')[2]} sample and {file_name.split('_')[3][0]} points per radius ---")
    alpha, a, thresholds, k = open_thresholds(os.path.join(in_dir, file_name))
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
