import numpy as np
import matplotlib.pyplot as plt

def beta(alpha, gamma=0, xi=0):
    return gamma+alpha*np.cosh(np.abs(xi))-np.conjugate(alpha)*np.sinh(np.abs(xi))*np.exp(1j*np.angle(xi))

alpha = np.array([1 + 1j,2])
gamma = 0
xi = [0.01*np.exp(1j*np.pi/4), 1.3, -0.3, 1.3*np.exp(1j*np.pi/4)]

plt.figure()
plt.plot(alpha.real, alpha.imag, marker="o", label=r"$\alpha$")
for i in range(len(xi)):
    plt.plot(beta(alpha, gamma, xi[i]).real, beta(alpha, gamma, xi[i]).imag, marker="o", label=r"$\beta(\alpha)$")
plt.xlabel(r"Re($\beta$)")
plt.ylabel(r"Im($\beta$)")
plt.legend()
plt.show()
