import numpy  as np
from numpy import random
import scipy
import math
from scipy import linalg
import matplotlib
from matplotlib import pyplot as plt
import source as mycode  

def permute_matrix(string,dim):

    Matrix = np.zeros((dim,dim))
    for i in range(dim):
        permuted_i = int(string[i])
        Matrix[permuted_i][i] = 1 

    return Matrix

def rank_estimation(M,eps):

    eig,vec = np.linalg.eig(M.dot(np.conj(M).T))

    rank = 0
    for i in range(len(eig)):
        if(abs(eig[i]) > eps):
            rank = rank + 1 

    return int(rank)


def GaussianUnitaryEnsemble(mu,sigma,dim):

    gaussian_diag = np.random.normal(mu,math.sqrt(2)*sigma,dim)

    G = np.zeros((dim,dim),dtype = complex)

    for i in range(dim):
        G[i][i] = gaussian_diag[i]

    for i in range(dim-1):
        gaussian_real = np.random.normal(mu,sigma,dim-i-1)
        gaussian_imag = np.random.normal(mu,sigma,dim-i-1)
        for k in range(dim-i-1):
            G[i][k] = gaussian_real[k] + 1j*gaussian_imag[k]
            G[k][i] = gaussian_real[k] - 1j*gaussian_imag[k]

    return G

def extract_submatrix(matrix, n):
    return [row[:n] for row in matrix[:n]]


def vector_random_projection(permute_string, vector, K):

    output = np.zeros(K,dtype= complex)

    for k in range(K):
        idx = int(permute_string[k]) 
        output[k] = vector[idx]

    return output

def vmn(m,n,Paulis,N):

    dim = 2**N
    L = len(Paulis)
    vm = np.zeros(dim)
    vn = np.zeros(dim)
    vm[m] = 1
    vn[n] = 1

    vec = np.zeros(L,dtype=complex)
    for i in range(L):
        P = Paulis[i]
        vec[i] = np.vdot(vm,P.dot(vn))

    return vec

Pauli_basis = np.load('Pauli_basis.npy')
N_loc = 4
N_full = int(2*N_loc)
dim_loc = 2**N_loc 
dim_full = 2**N_full
r = 2
r2 = r*r

# Vec_basis = mycode.RandomUnitary(dim_loc)
# np.save('RandomBasis.npy',Vec_basis)

# Vec_basis = np.load('RandomBasis.npy')
# state = np.zeros(dim_full,dtype= complex)
# Q = np.zeros((r*r,dim_full),dtype= complex)

# for m in range(r):
#     vm = Vec_basis[:,m]
#     for n in range(r):
#         vn = Vec_basis[:,n]
#         for P in range(dim_full):
#             Q[r*m + n][P] = np.vdot(vm,Pauli_basis[P].dot(vn))

# np.save('Q.npy',Q)

Q = np.load('Q.npy')
sampling_ratio = r2/dim_loc
Id = np.identity(r2)

U = np.zeros((r2,r2),dtype= complex)
set_size = 0
for i in range(dim_full):
    rand_num = np.random.uniform(0,1)
    if(rand_num < sampling_ratio):
        up = Q[:,i]
        U = U + mycode.projector(up,r2)
        set_size = set_size + 1


U = dim_loc*U/set_size
print(set_size,mycode.matrix_norm(U - Id,r2))








