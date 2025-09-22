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

Pauli_basis = np.load('Pauli_basis.npy')

N_loc = 4
N_full = int(2*N_loc)
dim_loc = 2**N_loc 
dim_full = 2**N_full

Vec_basis = np.identity(dim_loc)
V0 = np.zeros((dim_full,dim_full),dtype = complex)
state = np.zeros(dim_full,dtype = complex)
for i in range(dim_loc):
    v1 = Vec_basis[:,i]
    for j in range(dim_loc):
        v2 = Vec_basis[:,j]

        idx = dim_loc*i + j

        for p in range(dim_full):
            V0[p][idx] = np.vdot(v1,Pauli_basis[p].dot(v2))

np.save('V_std.npy',V0)

Vec_basis = mycode.RandomUnitary(dim_loc)
V1 = np.zeros((dim_full,dim_full),dtype = complex)
state = np.zeros(dim_full,dtype = complex)
for i in range(dim_loc):
    v1 = Vec_basis[:,i]
    for j in range(dim_loc):
        v2 = Vec_basis[:,j]
        idx = dim_loc*i + j
        for k in range(dim_full):
            V1[k][idx] = np.vdot(v1,Pauli_basis[k].dot(v2))

np.save('Randombasis.npy',Vec_basis)
np.save('V_rnd.npy',V1)



