import matplotlib.pyplot as plt
import numpy as np
from qutip import coherent, plot_wigner

from stellar_witness import *

# Create an exponential cat state
psi = exp_cat_state(n_truncate=32, amplitude=3)
psi = GKP(mu=0,  Delta=0.35, n_max=15, n_truncate=32)

# Set up a 3D projection plot that looks pretty for title page
fig = plt.figure(figsize=(8, 6), frameon=False)
ax = fig.add_subplot(1, 1, 1, projection="3d")
plot_wigner(psi, fig=fig, ax=ax, projection="3d", cmap="RdBu", colorbar=True)
plt.show()

