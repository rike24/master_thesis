import os
import numpy as np
import qutip as qt
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import cm

from stellar_witness import *



# test if the pi matrix expressions are equivalent
def test_pi_matrix():
    """
    Compare both expressions of the pi-matrices.
    """
    #  FIRST TEST
    # for k=7, z=random complex number
    k = 4
    z = np.random.uniform(0, 5) + 1j * np.random.uniform(0, 5)
    pi_matr_simple = pi_matrix_simplified(k, z)
    pi_matr = pi_matrix(k, z)

    test = True
    for i in range(k + 1):
        for j in range(k + 1):
            if np.abs(np.real(pi_matr[i, j]) - np.real(pi_matr_simple[i, j])) > 1e-8:
                print("Error in real part of pi_matrix at index (", i, ",", j, "):", np.real(pi_matr[i, j]), "vs", np.real(pi_matr_simple[i, j]))
                test = False
            if np.abs(np.imag(pi_matr[i, j]) - np.imag(pi_matr_simple[i, j])) > 1e-8:
                print("Error in imaginary part of pi_matrix at index (", i, ",", j, "):", np.imag(pi_matr[i, j]), "vs", np.imag(pi_matr_simple[i, j]))
                test = False
    if not test:
        print("Error test: pi_matrix(), the simplified expression does not match the original expression.")
    
    else:
        print("No errors found in pi_matrix()")

    print()


#test_pi_matrix()
