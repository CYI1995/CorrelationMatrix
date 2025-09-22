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

chi = 4
Letters1 = np.zeros(dim_loc)
for i in range(chi):
    Letters1[i] = 1

Letters2 = np.zeros(dim_loc)
for i in range(chi):
    Letters2[i+chi] = 1

LettersProjector = np.kron(np.diag(Letters1),np.diag(Letters2))

V_std = np.load('V_std.npy')*math.sqrt(dim_loc)
V_rnd = np.load('V_rnd.npy')*math.sqrt(dim_loc)
RandomSample = np.zeros(dim_full)
ratio = 1/dim_loc
for i in range(dim_full):
    random_temp = random.uniform(0,1)
    if(random_temp < ratio):
        RandomSample[i] = 1
RandomSample_Matrix = np.diag(RandomSample)

Projected_V_std = RandomSample_Matrix.dot(V_std.dot(LettersProjector))
Projected_V_rnd = RandomSample_Matrix.dot(V_rnd.dot(LettersProjector))


# Average_norm = 0
# for i in range(dim_full-1):
#     vi = Projected_V_std[:,i]
#     Average_norm = Average_norm+ abs(np.vdot(vi,vi)) 

# print('std',Average_norm/(dim_full))

# Average_norm = 0
# for i in range(dim_full-1):
#     vi = Projected_V_rnd[:,i]
#     Average_norm = Average_norm+ abs(np.vdot(vi,vi)) 

# print('rnd',Average_norm/(dim_full))

Average_inner_product = 0
for i in range(dim_full-1):
    vi = Projected_V_std[:,i]
    for j in range(i,dim_full):
        vj = Projected_V_std[:,j]
        Average_inner_product = Average_inner_product + abs(np.vdot(vi,vj))**2 

print('std',Average_inner_product/(dim_full*dim_full))

Average_inner_product = 0
for i in range(dim_full-1):
    vi = Projected_V_rnd[:,i]
    for j in range(i,dim_full):
        vj = Projected_V_rnd[:,j]
        Average_inner_product = Average_inner_product + abs(np.vdot(vi,vj))**2 

print('rnd',Average_inner_product/(dim_full*dim_full))