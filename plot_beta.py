import numpy as np
import matplotlib.pyplot as plt

def beta(alpha, gamma=0, xi=0):
    return gamma + alpha * np.cosh(np.abs(xi)) - np.conjugate(alpha) * np.sinh(np.abs(xi)) * np.exp(1j * np.angle(xi))
   
def distance(alpha):
    return np.abs(alpha[0] - alpha[1])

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

abs_xi = np.linspace(0, 1.5, 100)
phi = np.pi/4
distances = []
for i in range(len(abs_xi)):
    xi = abs_xi[i] * np.exp(1j * phi)
    beta_values = beta(alpha, gamma, xi)
    distances.append(distance(beta_values))
distances = np.array(distances)

plt.figure()
plt.plot(abs_xi, distances, label=r"$|\beta_2 - \beta_1|$")
plt.plot(abs_xi, distance(alpha)*np.ones(len(abs_xi)), color="red", linestyle="--", label=r"$|\alpha_2 - \alpha_1|$")
plt.xlabel(r"$|\xi|$")
plt.ylabel(r"$|\beta_2 - \beta_1|$")
plt.title(r"Plot of $|\beta_2 - \beta_1|$ with $\alpha_1$={0}, $\alpha_2$={1} and $\gamma$={2}, $\phi$={3:.2f}\pi".format(alpha[0], alpha[1], gamma, phi/np.pi))
plt.legend()
plt.show()

