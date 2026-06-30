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

# open and check saved thresholds 
filename_gkp = "thresholds_gkp_12345.npz"
filename_cat = "thresholds_cat_12345.npz"
filename_bin = "thresholds_bin_12345.npz"
filenames = [filename_gkp, filename_cat, filename_bin]

####################################################################################
# 
#  Compute data for displacement robustness analysis
# 
# ##################################################################################  

# set parameters for computation
compute_data = False
compute_raw_data = True
n_sigma = 10
n_samples = 100
sigma = np.linspace(10**(-6), 0.25, n_sigma)

# compute wigner fct of theoretical states only relevant for test plots of point selection
#W_gkp = qt.wigner(psi_gkp, xvec, xvec)
#W_cat = qt.wigner(psi_cat, xvec, xvec)
#W_bin = qt.wigner(psi_bin, xvec, xvec)

data_th = []
data_exp = []

for filename, psi, rho in zip(filenames, psi_states, rho_states):

    # check thresholds of saved data
    print(f"--- analyzing points for {filename.split('_')[1]} ---")
    alpha, a, thresholds, k = open_thresholds(os.path.join(in_dir, filename))
    for i in range(len(k)):
        print("k = {0}, threshold = {1:.4f}".format(k[i], thresholds[i]))
    #plot_point_selection(W, alpha, xvec)
    print()
    
    data_file_th = os.path.join(out_dir_data,  "robustness_th_" +filename[11:-4]+".npz")
    data_file_exp = os.path.join(out_dir_data, "robustness_exp_" +filename[11:-4]+".npz")

    if compute_data:
        data_dict_th = {
            "sigma": sigma,
            "mean": [],
            "std": [],
            "k": k,
            "thresholds": thresholds
        }
        data_dict_exp = {
            "sigma": sigma,
            "mean": [],
            "std": [],
            "k": k,
            "thresholds": thresholds
        }
        
        for s in sigma:

            mean_measurement_th, std_measurement_th = measure_witness(psi, alpha, a, n_samples, sigma=s)
            data_dict_th["mean"].append(mean_measurement_th)
            data_dict_th["std"].append(std_measurement_th)

            mean_measurement_exp, std_measurement_exp = measure_witness(rho, alpha, a, n_samples, sigma=s)
            data_dict_exp["mean"].append(mean_measurement_exp)
            data_dict_exp["std"].append(std_measurement_exp)

        # convert list entry to array for consistency
        data_dict_th["mean"] = np.array(data_dict_th["mean"])
        data_dict_th["std"]  = np.array(data_dict_th["std"])
        data_dict_exp["mean"] = np.array(data_dict_exp["mean"])
        data_dict_exp["std"]  = np.array(data_dict_exp["std"])

        # save intermediate data for robustness plot
        np.savez(data_file_th,  **data_dict_th)
        np.savez(data_file_exp, **data_dict_exp)

    else: # open saved data instead
        data_dict_th  = np.load(data_file_th)
        data_dict_exp = np.load(data_file_exp)
        
    data_th.append(data_dict_th)
    data_exp.append(data_dict_exp)
    
    # compute raw data for bound plot (check bias)
    data_file_raw = os.path.join(out_dir_data,  "robustness_raw_" +filename[11:-4]+".npz")
    
    if compute_raw_data:

        data_dict_raw = {
            "sigma": sigma,
            "th": [],
            "exp": [],
            "k": k,
            "thresholds": thresholds
        }
        
        for s in sigma:

            witness_msmt_th  = measure_witness_raw(psi, alpha, a, n_samples, sigma=s)
            witness_msmt_exp = measure_witness_raw(rho, alpha, a, n_samples, sigma=s)
            data_dict_raw["th"].append(witness_msmt_th)
            data_dict_raw["exp"].append(witness_msmt_exp)

        # save intermediate data for robustness plot
        np.savez(data_file_raw,  **data_dict_raw)
    
    else: # open saved data instead
        data_dict_raw  = np.load(data_file_raw)
    
####################################################################################
# 
#  Plots with errorbars for displacement robustness
# 
# ##################################################################################  

plot_error_bar = False

if plot_error_bar:
    
    out_dir_error_bar  = os.path.join(out_dir_figures, "error_bar")
    if not os.path.exists(out_dir_error_bar):
        os.makedirs(out_dir_error_bar)
    
    for filename, data_dict_th, data_dict_exp in zip(filenames, data_th, data_exp):

        # plot results and save to file
        colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

        plt.figure()
        plt.errorbar(x=data_dict_th["sigma"], y=data_dict_th["mean"], yerr=data_dict_th["std"], marker='o')

        k_min = np.argwhere(data_dict_th["thresholds"]<np.min(data_dict_th["mean"]-data_dict_th["std"])).flatten()
        if 0 not in k_min:
            k_min = 0
        else:
            k_min = k_min[-1]

        k_max = np.argwhere(data_dict_th["thresholds"]>np.max(data_dict_th["mean"]+data_dict_th["std"])).flatten()
        if len(data_dict_th["thresholds"])-1 not in k_max:
            k_max = len(data_dict_th["thresholds"])-1
        else:
            k_max = k_max[0]

        if k_min==0:
            min_value = np.min(data_dict_th["mean"]-data_dict_th["std"])
            plt.fill_between(
                x=[0, sigma[-1]], 
                y1=[min_value, min_value], 
                y2=[data_dict_th["thresholds"][0], data_dict_th["thresholds"][0]],
                color=colors[-1],  # force color
                alpha=0.2,
                label=f"k={0}"
            )
        for i in range(k_min+1, k_max+1):
            plt.fill_between(
                x=[0, sigma[-1]], 
                y1=[data_dict_th["thresholds"][i-1], data_dict_th["thresholds"][i-1]], 
                y2=[data_dict_th["thresholds"][i], data_dict_th["thresholds"][i]],
                color=colors[i-1],  # force color
                alpha=0.2,
                label=f"k={i}"
            )
        plt.xlabel(r"$\sigma_\alpha$")
        plt.ylabel(r"$\mathrm{Tr}[\psi W]$")
        plt.title("Witness measurement")
        plt.legend()
        plt.savefig(os.path.join(out_dir_error_bar, "robustness_"+filename[11:-4]+".png"))
        #plt.show()

        # plot results
        colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

        plt.figure()
        plt.errorbar(x=data_dict_exp["sigma"], y=data_dict_exp["mean"], yerr=data_dict_exp["std"], marker='o')

        k_min = np.argwhere(data_dict_exp["thresholds"]<np.min(data_dict_exp["mean"]-data_dict_exp["std"])).flatten()
        if 0 not in k_min:
            k_min = 0
        else:
            k_min = k_min[-1]

        k_max = np.argwhere(data_dict_exp["thresholds"]>np.max(data_dict_exp["mean"]+data_dict_exp["std"])).flatten()
        if len(data_dict_exp["thresholds"])-1 not in k_max:
            k_max = len(data_dict_exp["thresholds"])-1
        else:
            k_max = k_max[0]

        if k_min==0:
            min_value = np.min(data_dict_exp["mean"]-data_dict_exp["std"])
            plt.fill_between(
                x=[0, sigma[-1]], 
                y1=[min_value, min_value], 
                y2=[data_dict_exp["thresholds"][0], data_dict_exp["thresholds"][0]],
                color=colors[-1],  # force color
                alpha=0.2,
                label=f"k={0}"
            )
        for i in range(k_min+1, k_max+1):
            plt.fill_between(
                x=[0, sigma[-1]], 
                y1=[data_dict_exp["thresholds"][i-1], data_dict_exp["thresholds"][i-1]], 
                y2=[data_dict_exp["thresholds"][i], data_dict_exp["thresholds"][i]],
                color=colors[i-1],  # force color
                alpha=0.2,
                label=f"k={i}"
            )
        plt.xlabel(r"$\sigma_\alpha$")
        plt.ylabel(r"$\mathrm{Tr}[\psi W]$")
        plt.title("Witness measurement")
        plt.legend()
        plt.savefig(os.path.join(out_dir_error_bar, "robustness_"+filename[11:-4]+"_exp.png"))
        #plt.show()
    
####################################################################################
# 
#  Redo plots that mark upper and lower bound of confidence interval
# 
# ##################################################################################  

plot_bounds = False

if plot_bounds:
    
    out_dir_bounds  = os.path.join(out_dir_figures, "bounds")
    if not os.path.exists(out_dir_bounds):
        os.makedirs(out_dir_bounds)
    
    for filename, data_dict_th, data_dict_exp in zip(filenames, data_th, data_exp):

        # plot results and save to file
        colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

        plt.figure()
        plt.errorbar(x=data_dict_th["sigma"], y=data_dict_th["mean"], yerr=data_dict_th["std"], marker='o')

        k_min = np.argwhere(data_dict_th["thresholds"]<np.min(data_dict_th["mean"]-data_dict_th["std"])).flatten()
        if 0 not in k_min:
            k_min = 0
        else:
            k_min = k_min[-1]

        k_max = np.argwhere(data_dict_th["thresholds"]>np.max(data_dict_th["mean"]+data_dict_th["std"])).flatten()
        if len(data_dict_th["thresholds"])-1 not in k_max:
            k_max = len(data_dict_th["thresholds"])-1
        else:
            k_max = k_max[0]

        if k_min==0:
            min_value = np.min(data_dict_th["mean"]-data_dict_th["std"])
            plt.fill_between(
                x=[0, sigma[-1]], 
                y1=[min_value, min_value], 
                y2=[data_dict_th["thresholds"][0], data_dict_th["thresholds"][0]],
                color=colors[-1],  # force color
                alpha=0.2,
                label=f"k={0}"
            )
        for i in range(k_min+1, k_max+1):
            plt.fill_between(
                x=[0, sigma[-1]], 
                y1=[data_dict_th["thresholds"][i-1], data_dict_th["thresholds"][i-1]], 
                y2=[data_dict_th["thresholds"][i],   data_dict_th["thresholds"][i]],
                color=colors[i-1],  # force color
                alpha=0.2,
                label=f"k={i}"
            )
        plt.xlabel(r"$\sigma_\alpha$")
        plt.ylabel(r"$\mathrm{Tr}[\psi W]$")
        plt.title("Witness measurement")
        plt.legend()
        plt.savefig(os.path.join(out_dir_bounds, "robustness_"+filename[11:-4]+".png"))
        #plt.show()

        # plot results
        colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

        plt.figure()
        plt.errorbar(x=data_dict_exp["sigma"], y=data_dict_exp["mean"], yerr=data_dict_exp["std"], marker='o')

        k_min = np.argwhere(thresholds<np.min(data_dict_exp["mean"]-data_dict_exp["std"])).flatten()
        if 0 not in k_min:
            k_min = 0
        else:
            k_min = k_min[-1]

        k_max = np.argwhere(thresholds>np.max(data_dict_exp["mean"]+data_dict_exp["std"])).flatten()
        if len(thresholds)-1 not in k_max:
            k_max = len(thresholds)-1
        else:
            k_max = k_max[0]

        if k_min==0:
            min_value = np.min(data_dict_exp["mean"]-data_dict_exp["std"])
            plt.fill_between(
                x=[0, sigma[-1]], 
                y1=[min_value, min_value], 
                y2=[data_dict_exp["thresholds"][0], data_dict_exp["thresholds"][0]],
                color=colors[-1],  # force color
                alpha=0.2,
                label=f"k={0}"
            )
        for i in range(k_min+1, k_max+1):
            plt.fill_between(
                x=[0, sigma[-1]], 
                y1=[data_dict_exp["thresholds"][i-1], data_dict_exp["thresholds"][i-1]], 
                y2=[data_dict_exp["thresholds"][i], data_dict_exp["thresholds"][i]],
                color=colors[i-1],  # force color
                alpha=0.2,
                label=f"k={i}"
            )
        plt.xlabel(r"$\sigma_\alpha$")
        plt.ylabel(r"$\mathrm{Tr}[\psi W]$")
        plt.title("Witness measurement")
        plt.legend()
        plt.savefig(os.path.join(out_dir_bounds, "robustness_"+filename[11:-4]+"_exp.png"))
        #plt.show()    


