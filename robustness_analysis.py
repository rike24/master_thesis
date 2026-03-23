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
phase_space_limit = 3
n_points = 1000
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)

# sample points in complex phase space for witness
alpha, a = select_alpha_cat(psi, xvec)

# decide on small scale subset of points for descent witness
print("Calculating thresholds for witness with points I, III: ")
reduced_alpha_list = [alpha[0], alpha[2]]
reduced_a_list = [a[0], a[2]]
reduced_a_list = np.array(reduced_a_list) / np.linalg.norm(reduced_a_list, 1)
point_distance = np.abs(reduced_alpha_list[0] - reduced_alpha_list[1])
grid_spacing = xvec[1] - xvec[0]
print("Distance between points: ", point_distance)
print("Grid spacing of Wigner function: ", grid_spacing)

# run batch evaluation of thresholds for randomly displaced points
n_samples = 50
k_max = 4
r_displacement = np.random.normal(0, grid_spacing, size=(n_samples, 2))
r_displacement = np.abs(r_displacement)
phi_displacement = np.random.uniform(0, 2*np.pi, size=(n_samples, 2))
random_displacement = r_displacement * np.exp(1j * phi_displacement)
displaced_alpha_list = reduced_alpha_list + random_displacement

witness_measurements = []
for i in range(n_samples):

    witness = disp_parity(reduced_a_list, displaced_alpha_list[i], n_trunc)
    witness_measurements.append(np.abs((psi * witness).tr()))

np.array(witness_measurements)

    
# compute witness value for original state and original points
#threshold_k = compute_thresholds(reduced_alpha_list, reduced_a_list, k_max=k_max, n_runs=200)

alpha, a, thresholds, k = open_thresholds(os.path.join(cwd, "data", "thresholds", "thresholds.npz"))

# plot results for single check

plt.figure()
plt.plot(phase_space_limit,  phase_space_limit,  marker='.', color='white')
plt.plot(-phase_space_limit,  -phase_space_limit,  marker='.', color='white')
plt.scatter(displaced_alpha_list[:,0].real, displaced_alpha_list[:,0].imag, c=witness_measurements, cmap="viridis")
plt.scatter(displaced_alpha_list[:,1].real, displaced_alpha_list[:,1].imag, c=witness_measurements, cmap="viridis")
plt.colorbar(label=r"$|\mathrm{Tr}[\psi W]|$")
plt.xlabel(r"$\alpha_I$")
plt.ylabel(r"$\alpha_{III}$")
plt.title("Witness measurement values for displaced points")
plt.show()

total_displacement = np.sum(np.abs(r_displacement), axis=1)
plt.figure()
plt.scatter(total_displacement, witness_measurements, marker="o")
for i in range(2, len(thresholds)):
    plt.fill_between(x=[0, np.max(total_displacement)], 
                     y1=[thresholds[i-1], thresholds[i-1]], 
                     y2=[thresholds[i], thresholds[i]], 
                     alpha=0.2, label=f"k={i}")
    # plt.axhline(y=thresholds[i], color="black", linestyle="--")
plt.xlabel(r"$\sum_{\alpha}|\alpha - \alpha_i|$")
plt.ylabel(r"$\mathrm{Tr}[\psi W]$")
plt.title("Witness measurement values vs. distance to original point")
plt.legend()
plt.show()


