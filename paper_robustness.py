import numpy as np
import qutip as qt

from stellar_witness import *

# set parameters for hilbertspace and complex coordinate definition
n_trunc = 32    # even dimension
g = np.sqrt(2)  # set unit scaling factor hbar = 2 / g**2

# set output directory
cwd = os.getcwd()
in_dir = os.path.join(cwd, "paper", "thresholds")
out_dir_figures  = os.path.join(cwd, "paper", "figures")
out_dir_data     = os.path.join(cwd, "paper", "data")
if not os.path.exists(out_dir_figures):
    os.makedirs(out_dir_figures)
if not os.path.exists(out_dir_data):
    os.makedirs(out_dir_data)
    
# read in experimental state data
rho_gkp = qt.Qobj(np.load(os.path.join(cwd, "data", "rho_reconstructed_GKP.npy"), allow_pickle=True))
rho_cat = qt.Qobj(np.load(os.path.join(cwd, "data", "rho_reconstructed_cat.npy"), allow_pickle=True))
rho_bin = qt.Qobj(np.load(os.path.join(cwd, "data", "rho_reconstructed_binomial.npy"), allow_pickle=True))
rho_states = [rho_gkp, rho_cat, rho_bin]

# set state to analyze
psi_gkp = GKP(mu=0,  Delta=0.35, n_max=15, n_truncate=n_trunc)
psi_cat = exp_cat_state(n_truncate=n_trunc, amplitude=np.sqrt(2))
psi_bin = binomial_state(n_truncate=n_trunc)
psi_states = [psi_gkp, psi_cat, psi_bin]

# define phase space grid sample
phase_space_limit = 4
n_points = 2000
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)

# compute wigner fct of theoretical states
#W_gkp = qt.wigner(psi_gkp, xvec, xvec)
#W_cat = qt.wigner(psi_cat, xvec, xvec)
#W_bin = qt.wigner(psi_bin, xvec, xvec)

# open and check saved thresholds 
filename_gkp = "thresholds_gkp_12345.npz"
filename_cat = "thresholds_cat_12345.npz"
filename_bin = "thresholds_bin_12345.npz"
filenames = [filename_gkp, filename_cat, filename_bin]

for filename, psi, rho in zip(filenames, psi_states, rho_states):

    # check thresholds of saved data
    print(f"--- analyzing points for {filename.split('_')[1]} ---")
    alpha, a, thresholds, k = open_thresholds(os.path.join(in_dir, filename))
    for i in range(len(k)):
        print("k = {0}, threshold = {1:.4f}".format(k[i], thresholds[i]))
    #plot_point_selection(W, alpha, xvec)
    print()

    # compute measurement robustness for sets
    sigma = np.linspace(10**(-6), 0.25, 10)

    data_dict = {
        "sigma": sigma,
        "mean": [],
        "std": [],
        "k": k
    }
    for s in sigma:
        mean_measurement, std_measurement = measure_witness(psi, alpha, a, n_samples=10, sigma=s)
        data_dict["mean"].append(mean_measurement)
        data_dict["std"].append(std_measurement)
    
    # save intermediate data for robustness plot
    np.savez(os.path.join(out_dir_data, "robustness_"+filename[11:-4]+".npz"), **data_dict)

    # plot results and save to file
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    plt.figure()
    plt.errorbar(x=data_dict["sigma"], y=data_dict["mean"], yerr=data_dict["std"], marker='o')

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
    #plt.savefig(os.path.join(out_dir_figures, "robustness_"+filename[11:-4]+".png"))
    #plt.show()

    data = []
    for i in range(len(sigma)):
        mean_measurement, std_measurement = measure_witness(rho, alpha, a, n_samples=1000, sigma=sigma[i])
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
    #plt.savefig(os.path.join(out_dir_figures, "robustness_"+filename[11:-4]+"_exp.png"))
    #plt.show()


