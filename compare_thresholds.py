import numpy as np
import qutip as qt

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

file_names = os.listdir(in_dir)

# set state to analyze
n_fock = 7
psi = qt.fock_dm(n_trunc, n_fock)

# define phase space grid sample
phase_space_limit = 3.7
precision = 6 / 1000 
n_points = int(phase_space_limit/precision + 0.5)
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)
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
        
    ax.set_title("Theoretical Wigner Function")
    fig.colorbar(plt_wigner, ax=ax)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "wigner"+file_name[10:-4]+".png"))
    #plt.show()


