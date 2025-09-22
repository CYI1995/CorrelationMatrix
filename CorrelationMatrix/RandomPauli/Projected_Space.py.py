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

def Image_space(M):

    dim = len(M[0])
    IS = np.zeros((dim,dim),dtype = complex)
    eig,vec = np.linalg.eig(M)

    for i in range(dim):
        if(abs(eig[i]) > 0.01):
            IS = IS + mycode.projector(vec[:,i])

    return IS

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
    Letters2[i] = 1

LettersProjector = np.kron(np.diag(Letters1),np.diag(Letters2))

V_std = np.load('V_std.npy')
V_rnd = np.load('V_rnd.npy')

V_sampled = V_std.dot(LettersProjector)

r = 1/dim_loc
Accumulated_rank_list = np.zeros(dim_full)
Soft_rank_list = np.zeros(dim_full)
Projector_Sum = np.zeros((dim_full,dim_full),dtype = complex)
Image_of_Projector_Sum = np.zeros((dim_full,dim_full), dtype = complex)
Accumulated_rank= 0

Random_sample_list = np.zeros(dim_full)


# Norms_list = np.zeros(dim_full)
# for p in range(dim_full):
#     vp = V_sampled[p,:]
#     Norms_list[p] = abs(np.vdot(vp,vp))
    
# plt.scatter(np.linspace(1,dim_full,dim_full), Norms_list)
# plt.show()


# for i in range(dim_loc):
#     vP = V_std[i,:]
#     uP = V_sampled[i,:]
#     # print(np.vdot(vP,LettersProjector.dot(uP)))
#     print(np.vdot(uP,uP))

# plt.scatter(np.linspace(1,dim_full,dim_full),Norms_list)
# plt.show()

Instance = []

for i in range(dim_full):

    random_temp = random.uniform(0,1)
    if(random_temp < r):
        Random_sample_list[i] = 1
        xi = V_sampled[i,:]/math.sqrt(dim_loc)
        Instance.append(xi)
        Pxi = xi -  Image_of_Projector_Sum.dot(xi)
        fidelity = abs(np.vdot(Pxi,Pxi))
        if(fidelity > 0.001):
            Accumulated_rank = Accumulated_rank + 1
            Image_of_Projector_Sum = Image_of_Projector_Sum + mycode.projector(Pxi)/fidelity

    Accumulated_rank_list[i] = Accumulated_rank


np.save('Instance.npy',Instance)

X_list = np.linspace(1,dim_full,dim_full)
plt.scatter(X_list,Accumulated_rank_list,label = 'std')
plt.legend()
plt.show()

