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

def numerical_rank(V):

    VTV = (np.conj(V).T).dot(V)
    eig,vec = np.linalg.eig(VTV)

    if(np.max(eig) < 0.01):

        return 0
    
    else:

        return (np.sum(eig)/np.max(eig)).real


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

r = 4 
r2 = 16

V_std = np.load('V_std.npy')
V_rnd = np.load('V_rnd.npy')

plt.xlabel('sampling ratio')

num_R = 10
Batch = 50
eps = 0.01

ratio_list = np.zeros(num_R)
avg_est_rank_list = np.zeros(num_R)
avg_num_rank_list = np.zeros(num_R)

for n in range(num_R):
    
    r = (n+1)/(dim_loc*num_R) 

    est_rank_avg = 0
    num_rank_avg = 0
    

    for b in range(Batch):

        Sensing_vector = np.zeros(dim_full)
        for i in range(dim_full):
            rdm_num = np.random.uniform(0,1)
            if(rdm_num < r):
                Sensing_vector[i] = 1 
        Sensing_matrix = np.diag(Sensing_vector)
        Sampled_Vertical_SET = Sensing_matrix.dot(V_std)

        est_rank_avg = est_rank_avg + rank_estimation(Sampled_Vertical_SET,eps)
        num_rank_avg = num_rank_avg + numerical_rank(Sampled_Vertical_SET)

    est_rank_avg = est_rank_avg/Batch 
    num_rank_avg = num_rank_avg/Batch

    ratio_list[n] = r 
    avg_est_rank_list[n] = est_rank_avg 
    avg_num_rank_list[n] = num_rank_avg

plt.plot(ratio_list,avg_est_rank_list,marker='.',label = 'est_rank,std')
plt.plot(ratio_list,avg_num_rank_list,marker='x',label = 'num_rank,std')

ratio_list = np.zeros(num_R)
avg_est_rank_list = np.zeros(num_R)
avg_num_rank_list = np.zeros(num_R)

for n in range(num_R):
    
    r = (n+1)/(dim_loc*num_R) 

    est_rank_avg = 0
    num_rank_avg = 0
    

    for b in range(Batch):

        Sensing_vector = np.zeros(dim_full)
        for i in range(dim_full):
            rdm_num = np.random.uniform(0,1)
            if(rdm_num < r):
                Sensing_vector[i] = 1 
        Sensing_matrix = np.diag(Sensing_vector)
        Sampled_Vertical_SET = Sensing_matrix.dot(V_rnd)

        est_rank_avg = est_rank_avg + rank_estimation(Sampled_Vertical_SET,eps)
        num_rank_avg = num_rank_avg + numerical_rank(Sampled_Vertical_SET)

    est_rank_avg = est_rank_avg/Batch 
    num_rank_avg = num_rank_avg/Batch

    ratio_list[n] = r 
    avg_est_rank_list[n] = est_rank_avg 
    avg_num_rank_list[n] = num_rank_avg

plt.plot(ratio_list,avg_est_rank_list,marker='.',label = 'est_rank,rnd')
plt.plot(ratio_list,avg_num_rank_list,marker='x',label = 'num_rank,rnd')


plt.legend()
plt.show()



