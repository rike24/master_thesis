import os, sys, inspect
import numpy as np
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir) 

from stellar_witness import *

# set parameters for hilbertspace and complex coordinate definition
n_trunc = 32    # even dimension
g = np.sqrt(2)  # set unit scaling factor hbar = 2 / g**2

# set output directory
cwd = os.getcwd()
out_dir = os.path.join(cwd, "data", "thresholds")
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

# set state to analyze
psi = exp_cat_state(n_trunc, amplitude=3)

# define phase space grid sample
phase_space_limit = 6
n_points = 1000
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)

# sample points in complex phase space for witness
alpha = select_alpha_cat(psi, xvec)
a = np.array([-1,1,1,1,1,-1,-1])
a = a / np.linalg.norm(a, 1)

# decide on small scale subset of points for descent witness
reduced_alpha_list = [alpha[0], alpha[2]]
reduced_a_list = [a[0], a[2]]
reduced_a_list = np.array(reduced_a_list) / np.linalg.norm(reduced_a_list, 1)

# read in data for thresholds of randomly displaced points
threshold_files = [f for f in os.listdir(out_dir) if f.startswith("thresholds_")]

all_thresholds = []
all_displaced_alpha = []
for f in threshold_files:
    data = np.load(os.path.join(out_dir, f))
    all_thresholds.append(data["thresholds"])
    all_displaced_alpha.append(data["alpha"])
all_thresholds = np.array(all_thresholds)
all_displaced_alpha = np.array(all_displaced_alpha) 

# read in data for original points and thresholds
alpha, _, thresholds, _ = open_thresholds(os.path.join(out_dir, "thresholds.npz"))

# create plots for analysis of results
plt.figure()
plt.errorbar(np.arange(5), np.mean(all_thresholds, axis=0), yerr=np.std(all_thresholds, axis=0), marker="o")
plt.xlabel("k")
plt.ylabel("witness threshold")
plt.show()

displacement_point_I   = np.abs(all_displaced_alpha[:,0]-reduced_alpha_list[0])
displacement_point_III = np.abs(all_displaced_alpha[:,1]-reduced_alpha_list[1])

plt.figure()
plt.hist(displacement_point_I,   bins=20, alpha=0.5, label="point I")
plt.hist(displacement_point_III, bins=20, alpha=0.5, label="point III")
plt.xlabel(r"$|\alpha - \alpha_i|$")
plt.ylabel("Frequency")
plt.legend()
plt.title("Distribution of displaced points in phase space")
plt.show()

# compute witness measurement values for displaced points
data = []
for i in range(len(all_displaced_alpha)):

    witness = disp_parity(reduced_a_list, all_displaced_alpha[i], n_trunc)
    witness_measurements = np.abs((psi * witness).tr())
    displacement_im  = np.abs(all_displaced_alpha[i,0].imag-reduced_alpha_list[0].imag)
    displacement_im += np.abs(all_displaced_alpha[i,1].imag-reduced_alpha_list[1].imag)
    data.append([displacement_point_I[i], displacement_point_III[i], witness_measurements, displacement_im])

witness = disp_parity(reduced_a_list, reduced_alpha_list, n_trunc)
witness_measurements = np.abs((psi * witness).tr())
data.append([0, 0, witness_measurements, 0])
data = np.array(data)
# sort data by distance to original points
data = data[np.argsort(data[:,0])]

plt.figure()
plt.scatter(data[:,0], data[:,1], c=data[:,2], cmap="viridis")
plt.colorbar(label=r"$|\mathrm{Tr}[\psi W]|$")
plt.xlabel(r"$|\alpha - \alpha_I|$")
plt.ylabel(r"$|\alpha - \alpha_{III}|$")
plt.title("Witness measurement values for displaced points")
plt.show()

plt.figure()
plt.scatter(data[:,3], data[:,2], marker="o")
for i in range(2, len(thresholds)):
    plt.fill_between(x=[0, np.max(data[:,3])], 
                     y1=[thresholds[i-1], thresholds[i-1]], 
                     y2=[thresholds[i], thresholds[i]], 
                     alpha=0.2, label=f"k={i}")
    # plt.axhline(y=thresholds[i], color="black", linestyle="--")
plt.xlabel(r"$\sum_{\alpha}|\mathcal{I}(\alpha - \alpha_i)|$")
plt.ylabel(r"$\mathrm{Tr}[\psi W]$")
plt.title("Witness measurement values vs. distance on imaginary axis")
plt.legend()
plt.show()

plt.figure()
plt.scatter(data[:,0] + data[:,1], data[:,2], marker="o")
for i in range(2, len(thresholds)):
    plt.fill_between(x=[0, np.max(data[:,0]+data[:,1])], 
                     y1=[thresholds[i-1], thresholds[i-1]], 
                     y2=[thresholds[i], thresholds[i]], 
                     alpha=0.2, label=f"k={i}")
    # plt.axhline(y=thresholds[i], color="black", linestyle="--")
plt.xlabel(r"$\sum_{\alpha}|\alpha - \alpha_i|$")
plt.ylabel(r"$\mathrm{Tr}[\psi W]$")
plt.title("Witness measurement values vs. distance to original point")
plt.legend()
plt.show()

# plot results
