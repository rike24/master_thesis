import os, sys, inspect
import numpy as np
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
out_dir = os.path.join(cwd, "data", "figures")
in_dir  = os.path.join(cwd, "data", "measure", "fock")
if not os.path.exists(out_dir):
    os.makedirs(out_dir)
if not os.path.exists(in_dir):
    os.makedirs(in_dir)

file_names_all = os.listdir(in_dir)
#file_names = [file_name for file_name in file_names_all if "spiral" in file_name]
file_names = file_names_all

# set state to analyze
n_fock = 7
psi = qt.fock_dm(n_trunc, n_fock)
file_name_exp = "rho_reconstructed_GKP.npy"
rho = qt.Qobj(np.load(os.path.join(cwd, "data", file_name_exp), allow_pickle=True))
experimental_data = False

# define phase space grid sample
phase_space_limit = 6
n_points = 2000
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)

for file_name in file_names:
    
    alpha, a, thresholds, k = open_thresholds(os.path.join(in_dir, file_name))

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
    plt.savefig(os.path.join(out_dir, "robustness_"+file_name[11:-4]+".png"))
    #plt.show()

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
    plt.savefig(os.path.join(out_dir, "robustness_"+file_name_exp[0:-4]+"_exp.png"))
    plt.show()

