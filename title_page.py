import matplotlib.pyplot as plt
import numpy as np
from qutip import coherent, plot_wigner

from stellar_witness import *

# set parameters for hilbertspace and complex coordinate definition
n_trunc = 32    # even dimension
g = np.sqrt(2)  # set unit scaling factor hbar = 2 / g**2

# Create an exponential cat state
psi = exp_cat_state(n_truncate=32, amplitude=3)
psi = GKP(mu=0,  Delta=0.35, n_max=15, n_truncate=32)

# Set up a 3D projection plot that looks pretty for title page
fig = plt.figure(figsize=(8, 6), frameon=False)
ax = fig.add_subplot(1, 1, 1, projection="3d")
plot_wigner(psi, fig=fig, ax=ax, projection="3d", cmap="RdBu", colorbar=True)
plt.show()


# set state to analyze
n_fock = 7


# define phase space grid sample
phase_space_limit = 3.7
precision = 6 / 1000 
n_points = int(phase_space_limit/precision + 0.5)
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)
#W = qt.wigner(psi, xvec, xvec, g=g)


# plot point set in batch and Wigner function 
W = qt.wigner(psi, xvec, xvec, g=g)


nrm = mpl.colors.Normalize(-W.max(), W.max())
fig, ax = plt.subplots(8, 8, figsize=(10, 10))
for i in range(8):
    for j in range(8):
        psi = binomial_state(n_trunc, fock_states=(i, j))
        W = qt.wigner(psi, xvec, xvec, g=g)
        print(f"--- plotting Wigner function for binomial state with fock states ({i}, {j}) ---")
        plt_wigner = ax[i, j].contourf(xvec, xvec, W, 100, cmap=cm.RdBu, norm=nrm, colorbar=False)
        ax[i, j].set_xticks([])
        ax[i, j].set_yticks([])

        if i==j: continue
        plt_wigner = ax[j, i].contourf(xvec, xvec, W, 100, cmap=cm.RdBu, norm=nrm, colorbar=False)
        
        ax[j, i].set_xticks([])
        ax[j, i].set_yticks([])
        # skip already plotted states
        if j > i:
            continue
fig.sharex_axes = True
fig.sharey_axes = True
fig.tight_layout()
plt.savefig("figures/binomial_states_wigner.png", dpi=300)
plt.savefig("figures/binomial_states_wigner.pdf")
plt.show()
