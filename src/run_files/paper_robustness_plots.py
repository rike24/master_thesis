import os, sys, inspect
import numpy as np
import qutip as qt

current_dir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir) 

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
compute_raw_data = False
n_sigma = 100
n_samples = 1000
sigma = np.linspace(10**(-6), 0.25, n_sigma)

# compute wigner fct of theoretical states only relevant for test plots of point selection
#W_gkp = qt.wigner(psi_gkp, xvec, xvec)
#W_cat = qt.wigner(psi_cat, xvec, xvec)
#W_bin = qt.wigner(psi_bin, xvec, xvec)

data_raw = []
exp_msmt = []

for filename, psi, rho in zip(filenames, psi_states, rho_states):

    # check thresholds of saved data
    print(f"--- analyzing points for {filename.split('_')[1]} ---")
    alpha, a, thresholds, k = open_thresholds(os.path.join(in_dir, filename))
    for i in range(len(k)):
        print("k = {0}, threshold = {1:.4f}".format(k[i], thresholds[i]))
    #plot_point_selection(W, alpha, xvec)
    print()

    exp_witness_msmt, _ = measure_witness(rho, alpha, a, 1, sigma=0)
    exp_msmt.append(exp_witness_msmt)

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
    
    data_raw.append(data_dict_raw)

####################################################################################
# 
#  Plots for displacement robustness analysis, paper figures
# 
# ##################################################################################  

plot_paper = True

if plot_paper:
    
    out_dir_paper  = os.path.join(out_dir_figures, "error_bar")
    if not os.path.exists(out_dir_paper):
        os.makedirs(out_dir_paper)
    
    for filename, exp_witness_msmt, data_dict_raw in zip(filenames, exp_msmt, data_raw):

        # plot results and save to file
        colors = [
            "#882255",  # wine

            "#D55E00",  # vermillion
            "#E69F00",  # orange

            "#DDCC77",  # sand
            "#999933",  # olive

            "#117733",  # green
            "#44AA99",  # teal
            "#88CCEE",  # light cyan

            "#4477AA",  # medium blue
            "#030FE4",  # deep blue

            "#000000",  # slate blue-gray
        ]

        plt.figure()
        #plt.errorbar(x=data_dict_th["sigma"], y=data_dict_th["mean"], yerr=data_dict_th["std"], marker='o')
        if "gkp" in filename:
            min_value, max_value = plot_confidence_bands_copy(sigma[0:40], data_dict_raw["th"][0:40], color='k')
            #min_value, _ = plot_confidence_bands_copy(sigma[0:40], data_dict_raw["exp"][0:40], color='royalblue')
            plot_threshold_bounds(data_dict_raw["thresholds"][0:40], min_value, max_value, x=sigma[0:40], colors=colors)
            plt.hlines(y=exp_witness_msmt, xmin=sigma[0], xmax=sigma[39], color='royalblue', linestyle='--', linewidth=2, label="exp")
        else:
            min_value, max_value = plot_confidence_bands_copy(sigma, data_dict_raw["th"], color='k')
            #min_value, _ = plot_confidence_bands_copy(sigma, data_dict_raw["exp"], color='royalblue')
            plot_threshold_bounds(data_dict_raw["thresholds"], min_value, max_value, x=sigma, colors=colors)
            plt.hlines(y=exp_witness_msmt, xmin=sigma[0], xmax=sigma[-1], color='royalblue', linestyle='--', linewidth=2, label="exp")
        
        plt.xlabel(r"$\sigma_\alpha$", fontsize=14)
        plt.ylabel(r"$\mathrm{Tr}[\hat{\rho} \hat{W}]$", fontsize=14)
        #plt.title("Witness measurement", fontsize=14)
        plt.grid(True, axis='x', linestyle='--')
        plt.legend(ncol=2, loc='lower left')
        plt.savefig(os.path.join(out_dir_paper, "robustness_"+filename[11:-4]+".pdf"))
        #plt.show()


####################################################################################
# 
#  Plots for displacement robustness analysis, Fock state n=7, cat alpha=3
# 
# ##################################################################################  

# set parameters for computation
compute_thesis = False
plot_thesis = False
n_sigma = 100
n_samples = 1000
sigma = np.linspace(10**(-6), 0.25, n_sigma)

# open and check saved thresholds 
in_dir = os.path.join(cwd, "data", "measure")
state_names = ["fock", "cat3"]
filenames = ["thresholds_fock7_spiral_3.npz", "thresholds_cat3_13.npz"]

psi_fock = qt.fock_dm(n_trunc, 7)
psi_cat = exp_cat_state(n_truncate=n_trunc, amplitude=3)
psi_states = [psi_fock, psi_cat]

data_raw = []

for filename, psi, state_name in zip(filenames, psi_states, state_names):

    # check thresholds of saved data
    print(f"--- analyzing points for {filename.split('_')[1]} ---")
    alpha, a, thresholds, k = open_thresholds(os.path.join(in_dir, state_name, filename))
    for i in range(len(k)):
        print("k = {0}, threshold = {1:.4f}".format(k[i], thresholds[i]))
    #plot_point_selection(W, alpha, xvec)
    print()

    # compute raw data for bound plot (check bias)
    data_file_raw = os.path.join(out_dir_data,  "robustness_raw_" +filename[11:-4]+".npz")
    
    if compute_thesis:

        data_dict_raw = {
            "sigma": sigma,
            "th": [],
            "exp": [],
            "k": k,
            "thresholds": thresholds
        }
        
        for s in sigma:

            witness_msmt_th  = measure_witness_raw(psi, alpha, a, n_samples, sigma=s)
            data_dict_raw["th"].append(witness_msmt_th)
            print(f"--- sigma = {s:.4f} ---")

        # save intermediate data for robustness plot
        np.savez(data_file_raw,  **data_dict_raw)
    
    else: # open saved data instead
        data_dict_raw  = np.load(data_file_raw)
    
    data_raw.append(data_dict_raw)
    

if plot_thesis:
    
    out_dir_thesis  = os.path.join(out_dir_figures, "thesis")
    if not os.path.exists(out_dir_thesis):
        os.makedirs(out_dir_thesis)
    
    for filename, exp_witness_msmt, data_dict_raw in zip(filenames, exp_msmt, data_raw):

        # plot results and save to file
        colors = [
            "#882255",  # wine

            "#D55E00",  # vermillion
            "#E69F00",  # orange

            "#DDCC77",  # sand
            "#999933",  # olive

            "#117733",  # green
            "#44AA99",  # teal
            "#88CCEE",  # light cyan

            "#4477AA",  # medium blue
            "#030FE4",  # deep blue

            "#000000",  # slate blue-gray
        ]

        plt.figure()
        #plt.errorbar(x=data_dict_th["sigma"], y=data_dict_th["mean"], yerr=data_dict_th["std"], marker='o')
        if "gkp" in filename:
            min_value, max_value = plot_confidence_bands_copy(sigma[0:40], data_dict_raw["th"][0:40], color='k')
            #min_value, _ = plot_confidence_bands_copy(sigma[0:40], data_dict_raw["exp"][0:40], color='royalblue')
            plot_threshold_bounds(data_dict_raw["thresholds"][0:40], min_value, max_value, x=sigma[0:40], colors=colors)
            plt.hlines(y=exp_witness_msmt, xmin=sigma[0], xmax=sigma[39], color='royalblue', linestyle='--', linewidth=2, label="exp")
        else:
            min_value, max_value = plot_confidence_bands_copy(sigma, data_dict_raw["th"], color='k')
            #min_value, _ = plot_confidence_bands_copy(sigma, data_dict_raw["exp"], color='royalblue')
            plot_threshold_bounds(data_dict_raw["thresholds"], min_value, max_value, x=sigma, colors=colors)
            #plt.hlines(y=exp_witness_msmt, xmin=sigma[0], xmax=sigma[-1], color='royalblue', linestyle='--', linewidth=2, label="exp")
        
        plt.xlabel(r"$\sigma_\alpha$", fontsize=14)
        plt.ylabel(r"$\mathrm{Tr}[\hat{\rho} \hat{W}]$", fontsize=14)
        #plt.title("Witness measurement", fontsize=14)
        plt.grid(True, axis='x', linestyle='--')
        plt.legend(ncol=2, loc='lower left')
        plt.savefig(os.path.join(out_dir_thesis, "robustness_"+filename[11:-4]+".pdf"))
        #plt.show()


