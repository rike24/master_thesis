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



def witness_phase_avg(n_truncate, r):
    """
    Returns the phase averaged diplaced parity operator for a given truncation.
    
    Parameters:
    n_truncate (int): The truncation level.
    r (float or array of floats): Radius of the diplacement.
    
    Returns:
    Qobj: The witness operator as a Qobj.
    """
    witness_matrix = np.eye(n_truncate)
    
    for i in range(n_truncate):
        witness_matrix[i,i] = (-1)**i * np.exp(-2*r**2) * sp.special.eval_laguerre(i, 4*r**2)
    
    witness_op = qt.Qobj(witness_matrix)
    
    return witness_op


def gds_element(k, m, r, gamma):
    """
    Calculate element of generalized displaced squeezed state, with real squeezing
    and complex displacement. Eq. 26 in Fiurasek.
    
    Parameters:
    k (int): matrix index, bra number state of projection.
    m (int): matrix index, ket number state of generalized state.
    r (float): Real squeezing parameter.
    gamma (complex float): Complex displacement parameter.
    
    Returns:
    float: matrix element of <k|D(gamma)S(r)|m>
    """
    
    mu = np.cosh(r)
    nu = np.sinh(r)

    coeff_m = np.zeros(m+1)
    coeff_k = np.zeros(k+1)
    
    gds_sum = 0
    for j in range(np.min([k,m])):
        
        coeff_m[m-j] = 1
        coeff_k[k-j] = 1

        gds_sum += (
            2**j * 1.0j**(k-j) * nu**(-j)
            *np.polynomial.hermite_e.hermeval(x=np.conjugate(gamma) / np.emath.sqrt(2*mu*nu), c=coeff_m)
            *np.polynomial.hermite_e.hermeval(x=(mu*gamma - nu*np.conjugate(gamma)) / np.emath.sqrt(-2*mu*nu), c=coeff_k)
            / (math.factorial(j)*math.factorial(m-j)*math.factorial(k-j))
        )
    
    gds_element = (
        np.sqrt(math.factorial(k)*math.factorial(m)/mu)
        *np.sqrt(nu/(2*mu))**(k+m)
        *np.exp(-np.abs(gamma)**2 / 2 + nu*np.conjugate(gamma)**2 / (2*mu))
        *gds_sum
    )
    
    return gds_element


def gds_matrix(k, n_truncate, r, gamma):
    """
    Calculate matrix of generalized displaced squeezed state, with real squeezing
    and complex displacement.
    
    Parameters:
    k (int):                matrix index, bra number state of projection.
    n_truncate (int):       the truncation level of the Hilbert space, effectively the sum truncation for
                            the phase symmetric witness operator.
    r (float):              Real squeezing parameter.
    gamma (complex float):  Complex displacement parameter.
    
    Returns:
    (k+1, k+1) ndarray: matrix expression of <m'|D(gamma)S(r)|n><n|D*(gamma)S*(r)|m> for m,m' = 0,1,...,k
    """
    
    gds = np.zeros((k+1, n_truncate), dtype=complex)

    for m in range(k+1):
        for n in range(n_truncate):
            gds[m,n] = gds_element(k, m, r, gamma) 
    
    gds_matrix = np.dot(gds, gds.T.conj())
    print("gds_matrix = ", gds_matrix)
    print("Shape of gds_matrix:", np.shape(gds_matrix))

    return qt.Qobj(gds_matrix)

gds_matrix(5,32,2,1+1j)





