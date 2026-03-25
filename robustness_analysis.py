import numpy as np
import qutip as qt

from stellar_witness import *

# set parameters for hilbertspace and complex coordinate definition
n_trunc = 32    # even dimension
g = np.sqrt(2)  # set unit scaling factor hbar = 2 / g**2

# set output directory
cwd = os.getcwd()
out_dir = os.path.join(cwd, "data", "measure")
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

# set state to analyze
psi = exp_cat_state(n_trunc, amplitude=3)

# define phase space grid sample
phase_space_limit = 6
n_points = 2000
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)

# sample points in complex phase space for witness
alpha, a = select_alpha_cat(psi, xvec)

# decide on small scale subset of points for descent witness
alpha, a, thresholds, k = open_thresholds(os.path.join(out_dir, "thresholds_cat3_12.npz"))

grid_spacing = xvec[1] - xvec[0]
print("Grid spacing of Wigner function: ", grid_spacing)

sigma = np.linspace(10**(-6), 5*grid_spacing, 10)

data = []
for i in range(len(sigma)):
    mean_measurement, std_measurement = measure_witness(psi, alpha, a, n_samples=100, sigma=sigma[i])
    data.append([sigma[i], mean_measurement, std_measurement])
data = np.array(data)

colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

plt.figure()
plt.errorbar(x=data[:,0], y=data[:,1], yerr=data[:,2], marker='o')
for i in range(2, len(thresholds)):
    plt.fill_between(
        x=[0, sigma[-1]], 
        y1=[thresholds[i-1], thresholds[i-1]], 
        y2=[thresholds[i], thresholds[i]],
        color=colors[i-1],  # force color
        alpha=0.2,
        label=f"k={i}"
    )
plt.xlabel(r"$\sigma_\alpha$")
plt.ylabel(r"$\mathrm{Tr}[\psi W]$")
plt.title("Witness measurement")
plt.legend()
plt.show()

