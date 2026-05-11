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
    plt.plot(beta(alpha, gamma, xi[i]).real, beta(alpha, gamma, xi[i]).imag, marker="o", label=r"$\xi_{0}={1:.2f} \cdot \exp(i{2:.2f}\pi)$".format(i+1, np.abs(xi[i]), np.angle(xi[i])/np.pi))
plt.xlabel(r"Re($\beta$)")
plt.ylabel(r"Im($\beta$)")
plt.title(r"Plot of $\beta$ for different $\xi$ with $\alpha_1$={0}, $\alpha_2$={1} and $\gamma$={2}".format(alpha[0], alpha[1], gamma))
plt.legend()
plt.show()
