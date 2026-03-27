import numpy as np
import qutip as qt

from stellar_witness import *

# set parameters for hilbertspace and complex coordinate definition
n_trunc = 32    # even dimension
g = np.sqrt(2)  # set unit scaling factor hbar = 2 / g**2

# handle file and directory paths
cwd = os.getcwd()
out_dir = os.path.join(cwd, "data", "figures")
in_dir  = os.path.join(cwd, "data", "measure")
if not os.path.exists(out_dir):
    os.makedirs(out_dir)
if not os.path.exists(out_dir):
    os.makedirs(in_dir)

# set state to analyze
psi = GKP(mu=0,  Delta=0.35, n_max=15, n_truncate=n_trunc)
rho = qt.Qobj(
    np.load(os.path.join(cwd, "data", "rho_reconstructed_GKP.npy"), allow_pickle=True)
)
experimental_data = True

state_name = "cat3"
point_selection = [2,3,4]

point_str = "".join(map(str, point_selection))
name = state_name + "_" + point_str


# define phase space grid sample
phase_space_limit = 6
n_points = 2000
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)

alpha, a, thresholds, k = open_thresholds(os.path.join(in_dir, "thresholds_"+name+".npz"))

sigma = np.linspace(10**(-6), 5*(xvec[1] - xvec[0]), 10)

data = []
for i in range(len(sigma)):
    mean_measurement, std_measurement = measure_witness(psi, alpha, a, n_samples=100, sigma=sigma[i])
    data.append([sigma[i], mean_measurement, std_measurement])
data = np.array(data)

# plot results
colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

plt.figure()
plt.errorbar(x=data[:,0], y=data[:,1], yerr=data[:,2], marker='o')

k_min = np.argwhere(thresholds<(mean_measurement-std_measurement)).flatten()
if 0 not in k_min:
    k_min = 0
else:
    k_min = k_min[-1]

k_max = np.argwhere(thresholds>(mean_measurement+std_measurement)).flatten()
if len(thresholds)-1 not in k_max:
    k_max = len(thresholds)-1
else:
    k_max = k_max[0]

for i in range(k_min+1, k_max+1):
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
plt.savefig(os.path.join(out_dir, "robustness_"+name+".png"))
plt.show()

if experimental_data:
    data = []
    for i in range(len(sigma)):
        mean_measurement, std_measurement = measure_witness(rho, alpha, a, n_samples=100, sigma=sigma[i])
        data.append([sigma[i], mean_measurement, std_measurement])
    data = np.array(data)

    # plot results
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    plt.figure()
    plt.errorbar(x=data[:,0], y=data[:,1], yerr=data[:,2], marker='o')

    k_min = np.argwhere(thresholds<(mean_measurement-std_measurement)).flatten()
    if 0 not in k_min:
        k_min = 0
    else:
        k_min = k_min[-1]

    k_max = np.argwhere(thresholds>(mean_measurement+std_measurement)).flatten()
    if len(thresholds)-1 not in k_max:
        k_max = len(thresholds)-1
    else:
        k_max = k_max[0]

    for i in range(k_min+1, k_max+1):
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
    plt.savefig(os.path.join(out_dir, "robustness_"+name+"_exp.png"))
    plt.show()


