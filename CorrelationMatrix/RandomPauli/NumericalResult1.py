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

def binary_inner_product(v1,v2,n):

    b1 = mycode.dec_to_bin(v1,n)
    b2 = mycode.dec_to_bin(v2,n)

    return int(np.vdot(b1,b2))%2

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

def smin(M):

    eig,vec = np.linalg.eig(M)
    idx_sort = np.argsort(eig)

    d = len(M[0])
    for i in range(d):
        s_temp = eig[idx_sort[i]].real
        if(s_temp > 0.0):
            return s_temp 
        
    return 0


N = 8
d = int(2**N)


r = 8
S = np.zeros(r)
for i in range(r):
    S[i] = i

R = np.zeros((len(S),d))

for i in range(len(S)):
    x = S[i]
    for z in range(d):
        R[i][z] = (-1)**(binary_inner_product(x,z,N))

Runs = 2000

Results = np.zeros(Runs)

for nr in range(Runs):

    print(nr)

    arr = np.arange(d)
    random.shuffle(arr)
    P = np.zeros((r,r))
    num = 0
    for i in range(r):
        P = P + mycode.projector(R[:,arr[i]])

    Results[nr] = rank_estimation(P,0)

# np.save('Results1.npy',Results)
    
# Results = np.load('Results1.npy')

Rank_list = np.zeros(r+1)
for i in range(Runs):
    idx = int(Results[i])
    Rank_list[idx] = Rank_list[idx] + 1 

np.save('Rank_distribution_r8.npy',Rank_list)

# plt.scatter(np.arange(5), Rank_list)
# plt.show()

