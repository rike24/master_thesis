# testing file 

import os
import math
import numpy as np
import qutip as qt
import scipy as sp
import random as rnd
import heapq
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import cm

from stellar_witness import *
from phase_avg_witness import *



def test_witness_phase_avg():
    """
    Test the phase-averaged witness for a specific Fock state.
    """
    #  FIRST TEST
    # for N=1, a=1, alpha_r=0 the phase average witness should be equivalent to the parity operator
    witness = witness_phase_avg(10, a=1.0, alpha_r=0.0)
    parity_op = parity(10)

    test_1 = np.array_equal(witness, parity_op)
    if not test_1:
        print("Error test 1: witness_phase_avg(), testing default witness value does not match theoretical result.")

    # SECOND TEST
    # check if the witness actually is diagonal
    test_2 = True
    alpha_r = np.random.uniform(0,5,5)
    a = 2*np.random.randint(0,2,5)-1
    a = a / np.linalg.norm(a, 1)

    witness = witness_phase_avg(10, a, alpha_r)
    for i in range(10):
        for j in range(10):
            if i!=j:
                if np.abs(witness[i,j])>1e-8:
                    test_2 = False
    if not test_2:
        print("Error test 2: witness_phase_avg(), the witness is not diagonal.")

    # THIRD TEST
    # for n=0, the result should be equal to sum_{j=1}^N a_j \exp{-2r_j} |0><0|
    test_3 = False

    witness = witness_phase_avg(10, a, alpha_r)
    test_value = np.sum(np.array([a[i]*np.exp(-2*alpha_r[i]**2) for i in range(len(a))]))

    if np.abs(witness[0,0]-test_value)<1e-8:
        test_3 = True
    if not test_3:
        print("Error test 3: witness_phase_avg(), the witness values do not match theoretical result.")
    
    if test_1 and test_2 and test_3:
        print("No errors found in witness_phase_avg()")

    print()


def test_gds_element():
    """
    Test the elements of the generalized displaced squeezed states.
    """
    #  FIRST TEST
    # for no displacement we can easily check the first few elements
    test_1 = True

    n_truncate = 2
    k = 2
    r = np.random.uniform(0,5)
    gamma = 0.0 + 0.0j
    
    # precompute terms as in phase_avg_optimization_matrix()
    mu = np.cosh(r)
    nu = np.sinh(r)

    zn = -np.conjugate(gamma) / np.emath.sqrt(2*mu*nu)
    zl = (mu*gamma - nu*np.conjugate(gamma)) / np.emath.sqrt(-2*mu*nu)

    Hn = get_hermite_polynomials(n_truncate, zn)
    Hl = get_hermite_polynomials(k, zl)

    gds_00 = gds_element(0,0,mu,nu,gamma,Hn,Hl)
    test_value_00 = 1/np.sqrt(mu)
    if np.abs(gds_00-test_value_00)>1e-8:
        test_1 = False

    gds_10 = gds_element(1,0,mu,nu,gamma,Hn,Hl)
    test_value_10 = 0.0 + 0.0j
    if np.abs(gds_10-test_value_10)>1e-8:
        test_1 = False

    gds_01 = gds_element(0,1,mu,nu,gamma,Hn,Hl)
    test_value_01 = 0.0 + 0.0j
    if np.abs(gds_01-test_value_01)>1e-8:
        test_1 = False
    
    if not test_1:
        print("Error test 1: gds_element(), testing default state values do not match theoretical result.")

    if test_1:
        print("No errors found in gds_element()")

    print()


def test_gaussian_fock_basis():
    """
    Test the elements of the generalized displaced squeezed states.
    """
    #  FIRST TEST
    # for no displacement we can easily check the first few elements
    test_1 = True

    n_truncate = 2
    k = 2
    r = np.random.uniform(0.001,5)
    gamma = 0.0 + 0.0j
    mu = np.cosh(r)
    nu = np.sinh(r)

    zn = -np.conjugate(gamma) / np.emath.sqrt(2*mu*nu)
    zl = (mu*gamma - nu*np.conjugate(gamma)) / np.emath.sqrt(-2*mu*nu)

    Hn = get_hermite_polynomials(n_truncate, zn)
    Hl = get_hermite_polynomials(k, zl)
    
    gds_00 = gaussian_fock_basis(0,0,mu,nu,gamma,Hn,Hl)
    test_value_00 = 1/np.sqrt(mu)
    if np.abs(gds_00-test_value_00)>1e-8:
        test_1 = False

    gds_10 = gaussian_fock_basis(1,0,mu,nu,gamma,Hn,Hl)
    test_value_10 = 0.0
    if np.abs(gds_10-test_value_10)>1e-8:
        test_1 = False

    gds_01 = gaussian_fock_basis(0,1,mu,nu,gamma,Hn,Hl)
    test_value_01 = 0.0
    if np.abs(gds_01-test_value_01)>1e-8:
        test_1 = False
    
    if not test_1:
        print("Error test 1: gaussian_fock_basis(), testing default state values do not match theoretical result.")

    if test_1:
        print("No errors found in gaussian_fock_basis()")

    print()


def test_gds_matrix():
    """
    Test the projection of the generalized displaced squeezed states matrix.
    """
    


# set parameters for hilbertspace and complex coordinate definition
n_trunc = 32    # even dimension
g = np.sqrt(2)  # set unit scaling factor hbar = 2 / g**2

# define phase space grid sample
phase_space_limit = 4
n_points = 2000
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)

# set state to analyze
n_fock = 2
psi = qt.fock_dm(n_trunc, n_fock)

alpha_r, a = select_alpha_fock(n_fock, xvec)

# file handling
cwd = os.getcwd()
out_dir_pa = os.path.join(cwd, "data")
if not os.path.exists(out_dir_pa):
    os.makedirs(out_dir_pa)


#thresholds = compute_phase_avg_thresholds(n_trunc, a, alpha_r, k_min=0, k_max=3, n_attempts=100, output=True)
#k = [0,1,2,3]
#thresholds, k, n_trunc, a, alpha_r = open_thresholds_phase_avg(os.path.join(out_dir_pa, "thresholds_phase_avg.npz"))
#save_thresholds_phase_avg(os.path.join(out_dir_pa, "thresholds_phase_avg.npz"), n_trunc, a, alpha_r, thresholds, k_min=0, k_max=3)


#witness = witness_phase_avg(n_trunc, a, alpha_r)
#measure = np.abs((psi * witness).tr())
#stellar_rank = evaluate_stellar_rank(witness, thresholds, k, psi)
#
#print("Stellar rank for n_fock = {} is {}".format(n_fock, stellar_rank))
#print("Measure = {}".format(measure))
#print("Thresholds = {}".format(thresholds))


test_witness_phase_avg()
test_gds_element()
test_gaussian_fock_basis()
