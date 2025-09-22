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
# mycode.plot_spec(C_matrix,dim)
# plt.show()



U, S, Vh = np.linalg.svd(C_matrix)
V = np.conj(Vh).T
r = 16 
K = 20

arr = np.arange(dim)
Runs = 1000
Exp_C_matrix = np.zeros((K,K),dtype = complex)
Est_rank_avg = 0

for r in range(Runs):

    random.shuffle(arr)
    R = permute_matrix(arr,dim)
    RC_matrix = R.dot(C_matrix.dot(R.T))
    Truncated_C_Matrix = extract_submatrix(RC_matrix,K) + 1*GaussianUnitaryEnsemble(0,0.001,K)
    rank_temp = rank_estimation(Truncated_C_Matrix,0.001)

    Exp_C_matrix = Exp_C_matrix + Truncated_C_Matrix 
    Est_rank_avg = Est_rank_avg + rank_temp

Exp_C_matrix = Exp_C_matrix/Runs
Est_rank_avg = Est_rank_avg/Runs
print(Est_rank_avg)

mycode.plot_spec(Exp_C_matrix,K)
plt.show()


