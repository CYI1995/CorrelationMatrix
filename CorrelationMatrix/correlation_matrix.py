import numpy  as np
import scipy
import math
from scipy import linalg
import matplotlib
from matplotlib import pyplot as plt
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

Pauli_basis = np.load('Pauli_basis.npy')

N_loc = 4
N_full = int(2*N_loc)
dim_loc = 2**N_loc 
dim_full = 2**N_full

r = 4
Vec_basis = mycode.RandomUnitary(dim_loc)
# Vec_basis = np.identity(dim_loc)
lambda_set = np.zeros(r)
for i in range(r):
    lambda_set[i] = 1/r


state = np.zeros(dim_full,dtype = complex)
for i in range(r):
    Ai = Vec_basis[:,i]
    Bi = Vec_basis[:,i]
    state = state + math.sqrt(lambda_set[i])*np.kron(Ai,Bi)

T_cor = np.zeros((dim_full,dim_full),dtype = complex)
for i in range(dim_full):
    P1 = Pauli_basis[i]
    for j in range(dim_full):
        P2 = Pauli_basis[j]
        T_cor[i][j] = np.vdot(state,np.kron(P1,P2).dot(state))

np.save('Randombasis.npy',Vec_basis)
np.save('CorrelationMatrix_Randombasis.npy',T_cor)

# np.save('CorrelationMatrix_Standardbasis.npy',T_cor)

# mycode.plot_spec(T_cor,dim_full)
# plt.show()

# TT_cor = np.zeros((dim_full,dim_full),dtype=complex)
# for m in range(r):
#     vm = UA.dot(mycode.dec_to_bin(m,dim_loc))
#     for n in range(r):
#         print(m,n)

#         vn = UA.dot(mycode.dec_to_bin(n,dim_loc))
#         vec_temp = np.zeros(dim_full,dtype=complex)
#         for i in range(dim_full):
#             P = Pauli_basis[i]
#             vec_temp[i] = np.vdot(vn,P.dot(vm))
#             TT_cor = TT_cor + 1*mycode.projector(vec_temp,dim_full) /r


# mycode.plot_spec(TT_cor,dim_full)
# plt.show()



