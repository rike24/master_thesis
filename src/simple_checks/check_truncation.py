"""
Created on Wed Jul 08, 2026

@author: marike@student.chalmers.se

Script to check convergence of analytical expression for phase average integral. 
Part of master thesis work.
"""

import os
import math
import scipy as sc 
import numpy as np 
import matplotlib.pyplot as plt


# define parameters, arbitrary values for testing
n = 5 # matrix indices, max value of truncated dimension of Hilbert space
m = 1 # matrix indices, max value of truncated dimension of Hilbert space
gamma = 2 + 1j # complex number realisticly within the phase space limit of our Wigner fcts
xi = 1 - 0.5j  # complex number realisticly within the phase space limit of our Wigner fcts
r = 2 # real number, radius within the phase space limit of our observed Wigner fcts

# pre compute variables
abs_gamma = np.abs(gamma)
real_gamma = np.real(gamma)
imag_gamma = np.imag(gamma)
abs_xi = np.abs(xi)


# define I integral final expression
def I_analytical(n_sum, previous_sum=0, previous_index=0):
    
    print("Compute for I integral for {0}".format(n_sum))
    
    prefactor = 2*np.pi*np.exp(-2*abs_gamma**2)*(-1.0j)**(n+m)

    total_sum = 0

    for j in range(previous_index,n_sum+1):

        summand = 0

        summand_factor = r**(2*j)*np.exp(-2*j*abs_xi) / fact[j]

        for l in range(j+1):
            term = (
                np.exp(4*l*abs_xi)
                *sc.special.eval_hermitenorm(n+2*l, 2*real_gamma)
                *sc.special.eval_hermitenorm(m+2*(j-l), 2*imag_gamma)
                / (fact[j-l] * fact[l])
            )
            summand += term

        total_sum += summand_factor*summand

    total_sum *= prefactor
    total_sum += previous_sum
    
    return total_sum

N = np.arange(10, 100, 1)

fact = [math.factorial(k) for k in range(N[-1]+1)]
I = []
I.append(I_analytical(N[0]))
for i in range(1,len(N)):
    I.append(I_analytical(N[i], previous_sum=I[-1], previous_index=N[i-1]))
I = np.array(I)

plt.figure()
plt.plot(N, I, marker='o')
plt.xlabel(r'truncatiom index')
plt.ylabel(r'sum value')
plt.title(r'I estimation')
plt.show()
