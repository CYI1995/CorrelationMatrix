import numpy  as np
import scipy
import random
import math
from scipy import linalg
import matplotlib
from matplotlib import pyplot as plt
import scipy.linalg
import source as mycode 

def Action_Weyl(x,z,string,N):

    new_string = np.zeros(N)
    sgn = 0

    for i in range(N):
        x_bit = x[i]
        z_bit = z[i]
        new_string[i] = (string[i] + x_bit)%2 
        sgn = sgn + string[i]*z_bit 

    return (-1)**(sgn%2), new_string

def Weyl(x,z,N):

    dim = 2**N

    phase_angle = (int(np.vdot(x,z)%4))*math.pi/2
    phase = math.cos(phase_angle) + 1j*math.sin(phase_angle)

    P = np.zeros((dim,dim),dtype = complex)
    for i in range(dim):
        bit_i = mycode.dec_to_bin(i,N)
        sgn,new_bit = Action_Weyl(x,z,bit_i,N)
        new_i = mycode.bin_to_dec(new_bit,N)
        P[new_i][i] = sgn*phase
        # print(i,new_i)

    return P 


def numerical_rank(V):

    VTV = (np.conj(V).T).dot(V)
    eig,vec = np.linalg.eig(VTV)

    return (np.sum(eig)/np.max(eig)).real

def estimated_rank(V):

    eig,vec = np.linalg.eig(V)

    est_rank = 0

    for i in range(len(V[0])):
        if(abs(eig[i] > 0.01)):
            est_rank = est_rank + 1 

    return est_rank

def Image_space(M):

    dim = len(M[0])
    IS = np.zeros((dim,dim),dtype = complex)
    eig,vec = np.linalg.eig(M)

    for i in range(dim):
        if(abs(eig[i]) > 0.01):
            IS = IS + mycode.projector(vec[:,i])

    return IS

def get_submatrix(matrix_np, n):
    """
    Obtains the first n x n submatrix from a NumPy array.

    Args:
        matrix_np (np.ndarray): The original matrix as a NumPy array.
        n (int): The size of the square submatrix (n x n).

    Returns:
        np.ndarray: The n x n submatrix.
    """
    if n <= 0:
        return np.array([])
    
    # Use slicing: matrix_np[start_row:end_row, start_column:end_column]
    # Here, we want from row 0 up to (but not including) n,
    # and from column 0 up to (but not including) n.
    # NumPy handles out-of-bounds indexing gracefully by returning what's available.
    submatrix = matrix_np[:n, :n]
    return submatrix

Pauli_basis = np.load('Pauli_basis.npy')

N_loc = 4
N_full = int(2*N_loc)
dim_loc = 2**N_loc 
dim_full = 2**N_full

chi = 4
Letters1 = np.zeros(dim_loc)
for i in range(chi):
    Letters1[i] = 1

Letters2 = np.zeros(dim_loc)
for i in range(chi):
    Letters2[i] = 1

LettersProjector = np.kron(np.diag(Letters1),np.diag(Letters2))

V_std = np.load('V_std.npy')
V_rnd = np.load('V_rnd.npy')

V_sampled = V_rnd.dot(LettersProjector)

Instance = np.load('Instance.npy')
Instance = Instance.dot(np.conj(Instance).T)
Instance2 = get_submatrix(Instance,6)

for i in range(6):
    print(Instance2[i,:])

# mycode.plot_spec(Instance2)
# plt.show()

