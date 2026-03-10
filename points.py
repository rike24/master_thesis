import numpy as np
import qutip as qt
import matplotlib as mpl
import matplotlib.pyplot as plt

from matplotlib import cm
from stellar_witness import *

####################################################################################
# 
#  Section for comparing the points sample of the cat state
# 
# ##################################################################################


def select_indices_cat(W):
    
    # find global minimum of Wigner function, which is the central minimum of the cat state
    central_minima = np.unravel_index(W.argmin(), W.shape)
    if central_minima[0] != central_minima[1]:
        print("Warning: The global minimum of the Wigner function is not located at the center. This may lead to incorrect point selection.")
    
    # get both gaussian maxima, assuming no rotation of the cat state
    gaussian_max_1 = W[central_minima[0], 0:central_minima[1]].argmax()  
    gaussian_max_2 = W[central_minima[0], central_minima[1]:-1].argmax() 
    gaussian_max_2 += central_minima[1] 
    
    # get the maximum along the column of the central minimum  
    interference_max_1 = W[0:central_minima[0] , central_minima[1]].argmax()  
    interference_max_2 = W[central_minima[0]:-1, central_minima[1]].argmax()
    interference_max_2 += central_minima[0] 
    
    # get the second minimum along the column of the central minimum  
    interference_min_1 = W[0:interference_max_1,  central_minima[1]].argmin() 
    interference_min_2 = W[interference_max_2:-1, central_minima[1]].argmin() 
    interference_min_2 += interference_max_2 

    indices = [
        [central_minima[0],  central_minima[1]],     # point I
        [central_minima[0],  gaussian_max_1],        # point II
        [interference_max_2, central_minima[1]],     # point III
        [central_minima[0],  gaussian_max_2],        # point IV
        [interference_max_1, central_minima[1]],     # point V
        [interference_min_2, central_minima[1]],     # point VI
        [interference_min_1, central_minima[1]],     # point VII
    ]

    return indices


def get_complex_coordinates(indices, xvec, g=np.sqrt(2)):
    alpha = []
    for i in range(len(indices)):
        x = xvec[indices[i][1]]
        y = xvec[indices[i][0]]
        alpha.append(x + 1.0j * y)
    alpha = alpha / g  # rescaling to match the definition of the Wigner function
    return np.array(alpha)


def get_weights(W, indices):
    wigner_points = np.array([W[indices[i][0], indices[i][1]] for i in range(len(indices))])
    a = np.array(np.sign(wigner_points))
    a = a / np.linalg.norm(a, 1)    # normalized weights of points 
    return a

def test_point_selection(W, indices, xvec):
    
    # inverse indexing of Wigner function to get the correct coordinates of the selected points!!!
    #plt.figure()
    #plt.plot(xvec, W[W.shape[0]//2, :], label="Wigner function along x-axis")
    #plt.plot(xvec, W[:, W.shape[1]//2], label="Wigner function along y-axis")
    #plt.legend()
    #plt.show()

    nrm = mpl.colors.Normalize(-W.max(), W.max())
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))
    plt_wigner  = ax.contourf(xvec, xvec, W, 100, cmap=cm.RdBu, norm=nrm)
    #a = get_weights(W, indices)

    for i in range(len(indices)):
        x = xvec[indices[i][1]]
        y = xvec[indices[i][0]]
        ax.scatter(x, y, color="k", marker="x", s=100)
        ax.annotate(str(i+1), (x, y), textcoords="offset points", xytext=(10, 0), ha="center")
        #ax.annotate("{0:.2f}".format(W[indices[i][0], indices[i][1]]), (x, y), textcoords="offset points", xytext=(0, 10), ha="center")
        #ax.annotate("{0:.2f}".format(a[i]), (x, y), textcoords="offset points", xytext=(10, 0), ha="center")
        
    ax.set_title("Theoretical Wigner Function")
    fig.colorbar(plt_wigner, ax=ax)

    fig.tight_layout()
    plt.show()
    
    return


n_trunc = 20    # even dimension
g = np.sqrt(2)  # set unit scaling factor hbar = 2 / g**2

cwd = os.getcwd()
rho_cat_reconstructed = qt.Qobj(
    np.load(os.path.join(cwd, "data", "rho_reconstructed_cat.npy"), allow_pickle=True)
)
rho = rho_cat_reconstructed
psi = exp_cat_state(n_trunc, amplitude=np.sqrt(2))

phase_space_limit = 3
n_points = 500
xvec = np.linspace(-phase_space_limit, phase_space_limit, n_points)

W = qt.wigner(psi, xvec, xvec)

# new generalized method for selecting points
indices = select_indices_cat(W)
alpha_new = get_complex_coordinates(indices=indices, xvec=xvec)
a_new = get_weights(W, indices)

# almost hard coded method from preprint
W0 = qt.wigner(psi, xvec, 0)
W1 = qt.wigner(psi, 0, xvec)

max_ind=np.unravel_index(W0.argmax(), W.shape)
max_ind_p=np.unravel_index(W1.argmax(), W.shape)
min_ind=np.unravel_index(W.argmin(), W.shape)

f=np.sqrt(2)



# Cat point selection {I, II}, order {II, I}
# alpha=np.array([    xvec[max_ind[1]]/f         ,(xvec[min_ind[0]]+1.0j* xvec[min_ind[1]])/f ])
# a=np.array([1,-1])

# Cat point selection {I, II, IV}, order {II, IV, I}
# alpha=np.array([    xvec[max_ind[1]]/f  ,-xvec[max_ind[1]]/f        ,(xvec[min_ind[0]]+1.0j* xvec[min_ind[1]])/f ])
# a=np.array([1,1,-1])

# Cat point selection {I, II, III, IV}, order {II, IV, III, I}
# alpha=np.array([    xvec[max_ind[1]]/f  ,-xvec[max_ind[1]]/f , 1.0j*xvec[max_ind_p[1]]/f       ,(xvec[min_ind[0]]+1.0j* xvec[min_ind[1]])/f ])
# a=np.array([1,1,1,-1])

# Cat point selection {I, II, III, IV, V}, order {II, IV, III, V, I}
alpha=np.array([    xvec[max_ind[1]]/f  ,-xvec[max_ind[1]]/f , 1.0j*xvec[max_ind_p[1]]/f,-1.0j*xvec[max_ind_p[1]]/f       ,(xvec[min_ind[0]]+1.0j* xvec[min_ind[1]])/f ])
a=np.array([1,1,1,1,-1])
# reorder alpha 
alpha=np.array([(xvec[min_ind[0]]+1.0j* xvec[min_ind[1]])/f , -xvec[max_ind[1]]/f, -1.0j*xvec[max_ind_p[1]]/f, xvec[max_ind[1]]/f, 1.0j*xvec[max_ind_p[1]]/f])
a=np.array([-1,1,1,1,1])

# Cat point selection {I, III}
#print("Config 5+6")
#alpha=np.array([    0.7j/f         ,(xvec[min_ind[0]]+1.0j* xvec[min_ind[1]])/f ])
#a=np.array([1,-1])
#for i in range(len(a)):
#    print(a[i], alpha[i])
#    print(a_new[i], alpha_new[i])
#    print()
#print()

# Cat point selection {I, III, V}
#alpha=np.array([    0.7j/f     ,-0.7j/f     ,(xvec[min_ind[0]]+1.0j* xvec[min_ind[1]])/f ])
#a=np.array([1,1,-1])
#for i in range(len(a)):
#    print(a[i], alpha[i])
#    print(a_new[i], alpha_new[i])
#    print()
#print()

for i in range(len(a)):
    print("index", i)
    print(a[i], alpha[i])
    print(np.sign(a_new[i]), alpha_new[i]/f)
    print()