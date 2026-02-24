#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Feb 19 16:50:32 2024

@author: oliver
"""

import os
import math
import numpy as np
import qutip as qt
import scipy as sp
import random as rnd
import heapq


def binomial_state(n_truncate):
    out = qt.fock(n_truncate, 0) + qt.fock(n_truncate, 4)
    return qt.ket2dm(out.unit())


def exp_cat_state(n_truncate, amplitude):
    amplitude = np.sqrt(2)
    out = qt.coherent(n_truncate, amplitude) - qt.coherent(n_truncate, -1.0 * amplitude)
    return qt.ket2dm(out.unit())


def GKP(mu, Delta, n_max, n_truncate):
    """
    Creates the normalizable logical square GKP state.
    The implementation is based on the formula (7.7a) of the paper
    by V. V. Albert et al., Performance and structure of single-mode bosonic
    codes [PRA 97 032346 (2018)].

    Parameters
    ----------
    Delta: float
        Squeezing noise. between 0.25 and 0.5
    mu: int
        used to choose either zero-logical or one-logical GKPS state.
    n_max: int
        Determines the maximum number of peaks to be considered.
        The number of peaks is given by :math:`2 n_{max} + 1` Timo says 15. Maybe 20 to be safe?

    n_truncate: int
        Fock space cut-off.

    :return:
        qutip ket-state
        Normalized GKP state.

    """

    psi0 = qt.fock(n_truncate, 0)
    squeezing = qt.squeeze(n_truncate, -np.log(Delta))

    out = 0
    for n in range(-n_max, n_max):
        out += (
            np.exp((-np.pi / 2) * Delta**2 * (2 * n + mu) ** 2)
            * qt.displace(n_truncate, np.sqrt(np.pi / 2) * (2 * n + mu))
            * squeezing
        ) * psi0

    return qt.ket2dm(out.unit())


def fock_1(n_truncate):
    out = qt.fock(n_truncate, 1)
    return qt.ket2dm(out.unit())


def fock_2(n_truncate):
    out = qt.fock(n_truncate, 2)
    return qt.ket2dm(out.unit())


def parity(n_truncate):
    par = np.diag([1, -1] * int(np.ceil(n_truncate / 2)))
    par_op = qt.Qobj(par)
    return par_op


def disp_parity(a, alpha, g, n_truncate):
    
    alpha = alpha / g  # rescaling to match the definition of the Wigner function
    par = parity(n_truncate)
    witness = 0

    for i in range(len(a)):
        witness = (
            witness
            + a[i]
            * qt.displace(n_truncate, alpha[i])
            * par
            * qt.displace(n_truncate, alpha[i]).dag()
        )
    return witness


def pi_element(m, n, z):
    f = 0
    for p in range(min(m, n) + 1):
        temp = 0
        for s in range(m - p + 1):
            for t in range(n - p + 1):
                temp = temp + sp.special.binom(m - p, s) * sp.special.binom(
                    n - p, t
                ) * (1.0j) ** (s - t) * sp.special.eval_hermitenorm(
                    m + n - 2 * p - s - t, 2 * np.real(z)
                ) * sp.special.eval_hermitenorm(
                    s + t, 2 * np.imag(z)
                )
        f = f + temp / (
            math.factorial(p) * math.factorial(m - p) * math.factorial(n - p)
        )

    f = f * np.sqrt(math.factorial(m) * math.factorial(n)) * np.exp(-2 * np.abs(z) ** 2)
    return f


def pi_matrix(k, z):
    f = np.zeros((k + 1, k + 1), dtype=complex)
    for i in range(k + 1):
        for j in range(k + 1):

            f[i, j] = pi_element(i, j, z)
    return f


def dis_parity_pi(k, a, alpha, opt_p):
    f = 0
    x = opt_p[0]
    y = opt_p[1]
    r = opt_p[2]
    z = x + 1.0j * y
    if len(a) == 1:

        f = pi_matrix(k, z + alpha[0] * np.cosh(r) + np.conj(alpha[0]) * np.sinh(r))
    else:
        for i in range(len(a)):
            p = pi_matrix(k, z + alpha[i] * np.cosh(r) + np.conj(alpha[i]) * np.sinh(r))
            f = f + a[i] * p
            # print(sp.linalg.ishermitian(p))

    return f


def eig_pi(opt_p, k, a, alpha):

    f = 0
    if k == 0:
        f = dis_parity_pi(k, a, alpha, opt_p)[0][0]

    else:
        f = np.linalg.eigvalsh(dis_parity_pi(k, a, alpha, opt_p))  # 111
        f = np.max(f)
        # f=np.max(np.abs(f[0]))
        # f=np.max(np.abs(f[0]))
    return np.real(f) * (-1)  #!!!!!


def find_threshold(k, a, alpha, g):

    dmax = 4
    alpha = alpha / g  # rescaling to match the definition of the Wigner function
    initial_guess = [rnd.uniform(-4, 4), rnd.uniform(-4, 4), rnd.uniform(0, 2)]
    # initial_guess =[1,1,1]
    # bound=((-dmax,dmax),(-dmax,dmax),(0,10))
    # result=sp.optimize.minimize(eig_pi,initial_guess, args=(k,a,alpha),method='L-BFGS-B', bounds=bound) #’Nelder-Mead’,‘L-BFGS-B’
    # result=sp.optimize.minimize(eig_pi,initial_guess, args=(k,a,alpha),method='BFGS')
    result = sp.optimize.minimize(
        eig_pi, initial_guess, args=(k, a, alpha), method="Nelder-Mead"
    )  # , bounds=bound) #’Nelder-Mead’,‘L-BFGS-B’
    re_guess = result.x
    result = sp.optimize.minimize(eig_pi, re_guess, args=(k, a, alpha), method="BFGS")
    return (-1.0) * eig_pi(result.x, k, a, alpha)


def opt_dis(displacement, state, delta, n_trunc=32):
    x = displacement[0]
    y = displacement[1]
    alpha = x + 1.0j * y
    witness = disp_parity(np.array([0.5, -0.5]), np.array([delta, -delta]))
    # does this line do anything? No assignment of optimized witness?
    witness - qt.displace(n_trunc, alpha) * witness * qt.displace(n_trunc, alpha).dag()
    #witness = witness - qt.displace(n_trunc, alpha) * witness * qt.displace(n_trunc, alpha).dag()
    return np.real((-1) * (state * witness).tr())


def opt_wit(state, delta):
    dmax = 5
    initial_guess = [rnd.uniform(0, 1), rnd.uniform(0, 1)]
    bound = ((-dmax, dmax), (-dmax, dmax))
    result = sp.optimize.minimize(
        opt_dis, initial_guess, args=(state, delta), method="L-BFGS-B", bounds=bound
    )  # delta is defined as displacement +delta - delta, so 0.05d
    return [(-1.0) * opt_dis(result.x, state, delta), result.x]
