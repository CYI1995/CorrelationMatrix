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


def vec_pauli(x,z,V_set,dim_loc):

    idx = dim_loc * x + z

    return V_set[idx,:]


Pauli_X_basis = np.load('Pauli_X_basis.npy')
Pauli_Z_basis = np.load('Pauli_Z_basis.npy')

N_loc = 4
N_full = int(2*N_loc)
dim_loc = 2**N_loc 
dim_full = 2**N_full


V_std = np.load('V_std.npy')

psi = np.zeros(dim_full)
v = np.array([1,1,1,1])
chi = 3
Lambda_vec = np.zeros(dim_full,dtype = complex)
for x in range(chi):
    for y in range(chi):
        idx = dim_loc*x + y 
        Lambda_vec[idx] = 1
Lambda_matrix = np.diag(Lambda_vec)

x = 0
vec00 = Lambda_matrix.dot(vec_pauli(x,0,V_std,dim_loc)) 
for z in range(dim_loc):
    vec_temp = Lambda_matrix.dot(vec_pauli(x,z,V_std,dim_loc)) 
    print(vec_temp)
    

    








