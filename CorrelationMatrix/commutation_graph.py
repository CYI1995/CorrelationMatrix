import numpy  as np
import scipy
import math
from scipy import linalg
import matplotlib
from matplotlib import pyplot as plt
import source as mycode
import Pauli_basis


S = np.load('random_Pauli_sampling.npy')
L = len(S)

N = 4
G = np.zeros((L,L))
for i in range(L-1):
    si = S[i]
    for j in range(i+1,L):
        sj = S[j]
        innerproduct = Pauli_basis.symplectic_inner_product(si,sj,N)
        if(innerproduct ==1):
            G[i][j] = 1
            G[j][i] = 1 

print(G)