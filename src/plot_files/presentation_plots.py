import os, sys, inspect
import numpy as np
import matplotlib.pyplot as plt
from qutip import coherent, plot_wigner

current_dir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir) 

from stellar_witness import *

# set parameters for hilbertspace and complex coordinate definition
n_trunc = 32    # even dimension
g = np.sqrt(2)  # set unit scaling factor hbar = 2 / g**2


####################################################################################
# 
#  Plot Wigner function of some random states for presentation purposes
# 
# ##################################################################################

""" # Create an exponential cat state
psi = qt.fock(n_trunc, 0)
psi = qt.displace(n_trunc, 2.0)*psi
psi = phase_average(qt.ket2dm(psi))
#psi = rotate(n_trunc, np.pi/4)*psi
#psi = qt.squeeze(n_trunc, -0.5)*psi
#psi = GKP(mu=0, Delta=0.35, n_max=15, n_truncate=n_trunc)

# Set up a 3D projection plot that looks pretty for title page
fig = plt.figure(figsize=(8, 6), frameon=False)

ax = fig.add_subplot(1, 1, 1)

plot_wigner(
    psi,
    fig=fig,
    ax=ax,
    cmap="RdBu",
    colorbar=True
)

# Limit phase space region
ax.set_xlim(-5, 5)
ax.set_ylim(-5, 5)

# Axis labels
ax.set_xlabel(r"Re($\alpha$)", fontsize=18)
ax.set_ylabel(r"Im($\alpha$)", fontsize=18)

# Tick labels
ax.tick_params(axis="both", which="major", labelsize=16)

#plt.tight_layout()
plt.show() """


####################################################################################
# 
#  Plot Wigner function of Fock 7, with pa radii
# 
# ##################################################################################

# define phase space grid sample
phase_space_limit = 4
precision = 6 / 1000 
n_points = int(phase_space_limit/precision + 0.5)
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)
#W = qt.wigner(psi, xvec, xvec, g=g)


# set state to analyze
n_fock = 7
psi = qt.fock_dm(n_trunc, n_fock)

cwd = os.getcwd()
in_dir  = os.path.join(cwd, "data", "measure", "fock")

# plot point set in batch and Wigner function 
W = qt.wigner(psi, xvec, xvec, g=g)

for file_name in ["thresholds_fock7_spiral_3.npz"]:
    
    alpha, a, thresholds, k = open_thresholds(os.path.join(in_dir, file_name))
    alpha_r, a = select_alpha_fock(n_fock, xvec)

    alpha_r = alpha_r * np.sqrt(2)  # rescaling to match the definition of the Wigner function
    alpha, a = spiral_phase_displacement(n_points=3, alpha_radii=alpha_r, a_radii=a)

    nrm = mpl.colors.Normalize(-W.max(), W.max())
    fig = plt.figure(figsize=(8, 6), frameon=False)

    ax = fig.add_subplot(1, 1, 1)
    plt_wigner = ax.contourf(xvec, xvec, W, 100, cmap=cm.RdBu, norm=nrm)

    for i in range(len(alpha_r)):
        x = np.abs(alpha_r[i])
        circle = plt.Circle(
            (0, 0),
            x,
            fill=False,
            linestyle="--",
            linewidth=1.5,
            color='w',
            #color='#f5f6f7'
        )

        ax.add_patch(circle)
        #ax.scatter(x, y, color="#f5f6f7", marker="x", s=100)
        #ax.annotate(str(i + 1), (x, y), textcoords="offset points", xytext=(15, 0), ha="center", color="#04254a")
        #ax.annotate("{0:.2f}".format(W[indices[i][0], indices[i][1]]), (x, y), textcoords="offset points", xytext=(0, 10), ha="center")
        #ax.annotate("{0:.2f}".format(a[i]), (x, y), textcoords="offset points", xytext=(10, 0), ha="center")

        #ax.plot(0, 0, color='w', marker='x', markersize=8, markeredgewidth=1.5)
        #ax.plot(x, 0, color='w', marker='x', markersize=8, markeredgewidth=1.5)

    ax.plot(np.real(alpha), np.imag(alpha), color='k', marker='x', markersize=8, markeredgewidth=1.5, linestyle='')
        
    #ax.set_title("Theoretical Wigner Function")
    fig.colorbar(plt_wigner, ax=ax)
    
    # Axis labels
    #ax.set_xlabel(r"Re($\alpha$)", fontsize=18)
    #ax.set_ylabel(r"Im($\alpha$)", fontsize=18)

    # Tick labels
    ax.tick_params(axis="both", which="major", labelsize=16)
    plt.savefig(os.path.join(cwd, "figures", "wigner_fock7_radii_spiral.pdf"))

    #plt.show()


####################################################################################
# 
#  Plot Wigner function of cat 3, with points
# 
# ##################################################################################

"""
# define phase space grid sample
phase_space_limit = 6
precision = 6 / 3000 
n_points = int(phase_space_limit/precision + 0.5)
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)
#W = qt.wigner(psi, xvec, xvec, g=g)


# set state to analyze
psi = exp_cat_state(n_trunc, 3)

cwd = os.getcwd()
in_dir  = os.path.join(cwd, "data", "measure", "cat3")

# plot point set in batch and Wigner function 
W = qt.wigner(psi, xvec, xvec, g=g)

for file_name in ["thresholds_cat3_13.npz"]:
    
    alpha, a, thresholds, k = open_thresholds(os.path.join(in_dir, file_name))

    alpha = alpha * np.sqrt(2)  # rescaling to match the definition of the Wigner function

    nrm = mpl.colors.Normalize(-W.max(), W.max())
    fig = plt.figure(figsize=(8, 6), frameon=False)

    ax = fig.add_subplot(1, 1, 1)
    plt_wigner = ax.contourf(xvec, xvec, W, 100, cmap=cm.RdBu, norm=nrm)

    #for i in range(len(alpha)):
    #    x = alpha[i].real
    #    y = alpha[i].imag
    #    ax.scatter(x, y, color="#f5f6f7", marker="x", s=100)
    #    ax.annotate(str(i + 1), (x, y), textcoords="offset points", xytext=(15, 0), ha="center", color="#04254a")
    #    # ax.annotate("{0:.2f}".format(W[indices[i][0], indices[i][1]]), (x, y), textcoords="offset points", xytext=(0, 10), ha="center")
    #    # ax.annotate("{0:.2f}".format(a[i]), (x, y), textcoords="offset points", xytext=(10, 0), ha="center")
        
    #ax.set_title("Theoretical Wigner Function")
    fig.colorbar(plt_wigner, ax=ax)
    
    # Axis labels
    ax.set_xlabel(r"Re($\alpha$)", fontsize=18)
    ax.set_ylabel(r"Im($\alpha$)", fontsize=18)

    # Tick labels
    ax.tick_params(axis="both", which="major", labelsize=16)

    plt.show()
"""


####################################################################################
# 
#  Plot Wigner function of binomial states, for title page
# 
# ##################################################################################

"""
# set state to analyze
n_fock = 7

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
"""
