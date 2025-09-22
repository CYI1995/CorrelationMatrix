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
Rdm_basis = np.load('Randombasis.npy')
C_matrix = np.load('CorrelationMatrix_Randombasis.npy')

r = 4
CII = np.zeros((dim_full,dim_full))
for i in range(r):
    v_temp = vmn(i,i,Pauli_basis,N)
    CII = CII + mycode.projector(v_temp,dim_full)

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
R_SET = []
for b in range(Batch):
    random.shuffle(arr)
    R = permute_matrix(arr,dim_full)
    R_SET.append(R)

plt.xlabel('truncated dimension')
plt.ylabel('estimated rank')

Runs = 10
Dim_axis = np.zeros(Runs)
Rank1_axis = np.zeros(Runs)
Rank2_axis = np.zeros(Runs)
Rank3_axis = np.zeros(Runs)
Rank4_axis = np.zeros(Runs)
Est_rank_axis = np.zeros(Runs)

for r in range(Runs):
    K = 4 + 4*r

    rank1_est_temp = 0
    rank2_est_temp = 0
    rank3_est_temp = 0
    rank4_est_temp = 0

    for b in range(Batch):
        R = R_SET[b]

        RCII = R.dot(C_matrix.dot(R.T))
        TRCII = extract_submatrix(RCII,K) + 0*GaussianUnitaryEnsemble(0,0.001,K)
        rank1_est_temp = rank1_est_temp + rank_estimation(TRCII,0.001)

        # RCIX = R.dot(CIX.dot(R.T))
        # TRCIX = extract_submatrix(RCIX,K) + 0*GaussianUnitaryEnsemble(0,0.001,K)
        # rank2_est_temp = rank2_est_temp + rank_estimation(TRCIX,0.001)

        # RCXI = R.dot(CXI.dot(R.T))
        # TRCXI = extract_submatrix(RCXI,K) + 0*GaussianUnitaryEnsemble(0,0.001,K)
        # rank3_est_temp = rank3_est_temp + rank_estimation(TRCXI,0.001)

        # RCXX = R.dot(CXX.dot(R.T))
        # TRCXX = extract_submatrix(RCXX,K) + 0*GaussianUnitaryEnsemble(0,0.001,K)
        # rank4_est_temp = rank4_est_temp + rank_estimation(TRCXX,0.001)

    Dim_axis[r] = K 
    Rank1_axis[r] = rank1_est_temp/Batch
    # Rank2_axis[r] = rank2_est_temp/Batch
    # Rank3_axis[r] = rank3_est_temp/Batch
    # Rank4_axis[r] = rank4_est_temp/Batch


np.save('avg_rank_CII.npy',Rank1_axis)

plt.plot(Dim_axis,Rank1_axis,marker= '.',label = 'full')
# plt.plot(Dim_axis,Rank2_axis,marker= '.',label = 'IX')
# plt.plot(Dim_axis,Rank3_axis,marker= '.',label = 'XI')
# plt.plot(Dim_axis,Rank4_axis,marker= '.',label = 'XX')

plt.legend()
plt.show()
