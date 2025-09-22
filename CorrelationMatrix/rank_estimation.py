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

    U,S,Vh = np.linalg.svd(M)

    rank = 0
    for i in range(len(S)):
        if(S[i] > eps):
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
N = 4
dim_loc = 2**N
dim_full = 2**(2*N)

Rdm_basis = mycode.RandomUnitary(dim_loc)

Vertical_SET = np.load('Vertical_Set.npy')


num_R = 10
Batch = 50
eps = 0.01

ratio_list = np.zeros(num_R)
avg_rank_list = np.zeros(num_R)

for n in range(num_R):
    
    print(n)
    
    r = (n+1)/(dim_loc*num_R) 

    rank_avg = 0
    for b in range(Batch):

        Sensing_vector = np.zeros(dim_full)
        for i in range(dim_full):
            rdm_num = np.random.uniform(0,1)
            if(rdm_num < r):
                Sensing_vector[i] = 1 
        Sensing_matrix = np.diag(Sensing_vector)
        Sampled_Vertical_SET = Vertical_SET.dot(Sensing_matrix) 
        rank_temp = rank_estimation(Sampled_Vertical_SET,eps)

        rank_avg = rank_avg + rank_temp 

    rank_avg = rank_avg/Batch 

    ratio_list[n] = r 
    avg_rank_list[n] = rank_avg 

plt.plot(ratio_list,avg_rank_list,marker='.')
plt.show()



