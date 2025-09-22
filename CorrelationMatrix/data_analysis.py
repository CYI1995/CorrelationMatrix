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
dim_loc = 2**4
dim_full = 2**8
N = 4
C_matrix_rdm = np.load('CorrelationMatrix_Randombasis.npy')
C_matrix_std = np.load('CorrelationMatrix_Standardbasis.npy')

# r = 4
# CII = np.zeros((dim_full,dim_full))
# for i in range(r):
#     v_temp = vmn(i,i,Pauli_basis,N)
#     CII = CII + mycode.projector(v_temp,dim_full)

# CIX = np.zeros((dim_full,dim_full))
# v_temp = vmn(0,1,Pauli_basis,N)
# CIX = CIX + mycode.projector(v_temp,dim_full)
# v_temp = vmn(1,0,Pauli_basis,N)
# CIX = CIX + mycode.projector(v_temp,dim_full)
# v_temp = vmn(2,3,Pauli_basis,N)
# CIX = CIX + mycode.projector(v_temp,dim_full)
# v_temp = vmn(3,2,Pauli_basis,N)
# CIX = CIX + mycode.projector(v_temp,dim_full)

# CXI = np.zeros((dim_full,dim_full))
# v_temp = vmn(0,2,Pauli_basis,N)
# CXI = CXI + mycode.projector(v_temp,dim_full)
# v_temp = vmn(2,0,Pauli_basis,N)
# CXI = CXI + mycode.projector(v_temp,dim_full)
# v_temp = vmn(1,3,Pauli_basis,N)
# CXI = CXI + mycode.projector(v_temp,dim_full)
# v_temp = vmn(3,1,Pauli_basis,N)
# CXI = CXI + mycode.projector(v_temp,dim_full)

# CXX = np.zeros((dim_full,dim_full))
# v_temp = vmn(0,3,Pauli_basis,N)
# CXX = CXX + mycode.projector(v_temp,dim_full)
# v_temp = vmn(3,0,Pauli_basis,N)
# CXX = CXX + mycode.projector(v_temp,dim_full)
# v_temp = vmn(1,2,Pauli_basis,N)
# CXX = CXX + mycode.projector(v_temp,dim_full)
# v_temp = vmn(2,1,Pauli_basis,N)
# CXX = CXX + mycode.projector(v_temp,dim_full)

# arr = np.load('random_permutation.npy')

arr = np.arange(dim_full)

Batch = 100
RC_RDM_SET = []
RC_STD_SET = []
for b in range(Batch):
    random.shuffle(arr)
    R = permute_matrix(arr,dim_full)
    RC_rdm_matrix = R.dot(C_matrix_rdm.dot(R.T))
    RC_RDM_SET.append(RC_rdm_matrix)
    RC_std_matrix = R.dot(C_matrix_std.dot(R.T))
    RC_STD_SET.append(RC_std_matrix)

plt.xlabel('truncated dimension')
plt.ylabel('estimated rank')


Runs = 20
Dim_axis = np.zeros(Runs)
Rank1_axis = np.zeros(Runs)
Rank2_axis = np.zeros(Runs)

for r in range(Runs):
    K = 20 + 5*r

    rank1_est_temp = 0
    for b in range(Batch):
        RC_matrix = RC_STD_SET[b]
        Truncated_C_Matrix = extract_submatrix(RC_matrix,K)
        Truncated_C_Matrix = Truncated_C_Matrix + 0*GaussianUnitaryEnsemble(0,0.001,K)
        rank1_est_temp = rank1_est_temp + rank_estimation(Truncated_C_Matrix,0.001)

    rank2_est_temp = 0
    for b in range(Batch):
        RC_matrix = RC_RDM_SET[b]
        Truncated_C_Matrix = extract_submatrix(RC_matrix,K)
        Truncated_C_Matrix = Truncated_C_Matrix + 0*GaussianUnitaryEnsemble(0,0.001,K)
        rank2_est_temp = rank2_est_temp + rank_estimation(Truncated_C_Matrix,0.001)

    Dim_axis[r] = K 
    Rank1_axis[r] = rank1_est_temp/Batch
    Rank2_axis[r] = rank2_est_temp/Batch

plt.plot(Dim_axis,Rank1_axis,marker= '.',label = 'standard basis')
plt.plot(Dim_axis,Rank2_axis,marker= '.',label = 'random basis')

# RC_matrix = R.dot(CIX.dot(R.T))
# Runs = 30
# Dim_axis = np.zeros(Runs)
# Rank_axis = np.zeros(Runs)
# Const_axis = np.zeros(Runs)

# for r in range(Runs):

#     K = 20 + r
#     Truncated_C_Matrix = extract_submatrix(RC_matrix,K)
#     Truncated_C_Matrix = Truncated_C_Matrix + 1*GaussianUnitaryEnsemble(0,0.001,K)
#     Dim_axis[r] = K 
#     Rank_axis[r] = rank_estimation(Truncated_C_Matrix,0.001)

# plt.plot(Dim_axis,Rank_axis,marker='.',label = 'IX')

# RC_matrix = R.dot(CXI.dot(R.T))
# Runs = 30
# Dim_axis = np.zeros(Runs)
# Rank_axis = np.zeros(Runs)
# Const_axis = np.zeros(Runs)

# for r in range(Runs):

#     K = 20 + r
#     Truncated_C_Matrix = extract_submatrix(RC_matrix,K)
#     Truncated_C_Matrix = Truncated_C_Matrix + 1*GaussianUnitaryEnsemble(0,0.001,K)
#     Dim_axis[r] = K 
#     Rank_axis[r] = rank_estimation(Truncated_C_Matrix,0.001)

# plt.plot(Dim_axis,Rank_axis,marker='.',label = 'XI')


# RC_matrix = R.dot(CXX.dot(R.T))
# Runs = 30
# Dim_axis = np.zeros(Runs)
# Rank_axis = np.zeros(Runs)
# Const_axis = np.zeros(Runs)

# for r in range(Runs):

#     K = 20 + r
#     Truncated_C_Matrix = extract_submatrix(RC_matrix,K)
#     Truncated_C_Matrix = Truncated_C_Matrix + 1*GaussianUnitaryEnsemble(0,0.001,K)
#     Dim_axis[r] = K 
#     Rank_axis[r] = rank_estimation(Truncated_C_Matrix,0.001)

# plt.plot(Dim_axis,Rank_axis,marker='.',label = 'XX')

plt.legend()
plt.show()
