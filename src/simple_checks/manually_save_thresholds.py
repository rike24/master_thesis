"""
Created to save the thresholds for the fock state 7, with equidistant phase point selection.
Those were previously computed in the fock.ipynb notebook, but not saved as .npz files like
the other fock 7 witness configurations. The values were copied manually from the notebook
output and by running this script once added in the same formalism as in fock_analysis.py 
for the spiral and random configuration to be complete.
"""

import os
import numpy as np
import qutip as qt

from stellar_witness import *

# set output directory
cwd = os.getcwd()
out_dir = os.path.join(cwd, "data", "measure", "fock")
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

# define state and phase space parameters
n_fock = 7
phase_space_limit = 3.7
precision = 2*3/1000
n_points = int(phase_space_limit/precision + 0.5)
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)

alpha_radii, a_radii = select_alpha_fock(xvec=xvec, n=n_fock)

# enter data from fock.ipynb
n_phase = 2
filename = os.path.join(out_dir, "thresholds_fock7_equidistant_" + str(n_phase) + ".npz")
alpha, a = phase_displacement(n_phase, alpha_radii, a_radii)
thresholds = np.array([0.06666666666666685,
                        0.12443205023409074,
                        0.17870991409369413,
                        0.22980470755501364,
                        0.27489360131815854,
                        0.32097033811785347,
                        0.36319294712189415,
                        0.4119142211950131])
save_thresholds(filename, alpha, a, thresholds, k_min=0, k_max=7)

# enter data from fock.ipynb
n_phase = 3
filename = os.path.join(out_dir,"thresholds_fock7_equidistant_" + str(n_phase) + ".npz")
alpha, a = phase_displacement(n_phase, alpha_radii, a_radii)
thresholds = np.array([0.09090603750895668,
                        0.1652180128964741,
                        0.21029891637397702,
                        0.25340837195444044,
                        0.26172037367389,
                        0.26543992291219004,
                        0.29956607521251116,
                        0.3217437196694362])
save_thresholds(filename, alpha, a, thresholds, k_min=0, k_max=7)

# enter data from fock.ipynb
n_phase = 4
filename = os.path.join(out_dir, "thresholds_fock7_equidistant_" + str(n_phase) + ".npz")
alpha, a = phase_displacement(n_phase, alpha_radii, a_radii)
thresholds = np.array([0.034482758620689634,
                        0.06471847676861417,
                        0.09320647633741393,
                        0.11508743810512033,
                        0.13557518136803476,
                        0.15690922325468099,
                        0.18536752969150805,
                        0.28814584682988564])
save_thresholds(filename, alpha, a, thresholds, k_min=0, k_max=7)