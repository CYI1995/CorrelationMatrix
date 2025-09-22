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


dim = 2**8
C_matrix = np.load('CorrelationMatrix_Rtd.npy')
U, S, Vh = np.linalg.svd(C_matrix)
V = np.conj(Vh).T
r = 16 

Vectors = np.load('pauli_vector_set.npy')
arr = np.load('random_permutation.npy')
K = 40

Projected_Vectors = []

for i in range(len(Vectors)):

    v_temp = Vectors[i]
    for n in range(K+1,dim):
        idx = arr[n]
        v_temp[idx] = 0 

    v_temp = math.sqrt(dim/K)*v_temp 
    # norm = math.sqrt(abs(np.vdot(v_temp,v_temp)))
    # v_temp = v_temp/norm

    Projected_Vectors.append(v_temp) 


L = len(Projected_Vectors)
Eff_Id = np.zeros((L,L),dtype=complex)

for i in range(L):
    vi = Projected_Vectors[i]
    for j in range(L):
        vj = Projected_Vectors[j]
        Eff_Id[i][j] = np.vdot(vi,vj) 

Deff_Id = Eff_Id - np.identity(L)
print(mycode.matrix_norm(Deff_Id,L))