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
        if(abs(eig[i] > 0.0)):
            est_rank = est_rank + 1 

    return est_rank

Pauli_basis = np.load('Pauli_basis.npy')

N_loc = 4
N_full = int(2*N_loc)
dim_loc = 2**N_loc 
dim_full = 2**N_full


V_std = np.load('V_std.npy')
V_rnd = np.load('V_rnd.npy')



psi = np.zeros(dim_full)
v =np.array([1/4,1/4,1/4,1/4])
chi = len(v)
for i in range(chi):
    psi[i*dim_loc + i] = math.sqrt(v[i])

Lambda_vec = np.zeros(dim_full,dtype = complex)
for x in range(chi):
    for y in range(chi):
        idx = dim_loc*x + y 
        Lambda_vec[idx] = math.sqrt(v[x]*v[y]) 
Lambda_matrix = np.diag(Lambda_vec)



T_std = V_std.dot(Lambda_matrix.dot(np.conj(V_std).T))
T_rnd = V_rnd.dot(Lambda_matrix.dot(np.conj(V_rnd).T))

Sq_lambda_matrix = scipy.linalg.sqrtm(Lambda_matrix)

Runs = 100

NumOfSamples = np.zeros(Runs)
EstimatedRanks_Std = np.zeros(Runs)
EstimatedRanks_X_Std = np.zeros(Runs)
EstimatedRanks_Magic = np.zeros(Runs)



for n in range(Runs):

    RandomPauliXSampleVec = np.zeros(dim_full)
    population = range(dim_loc) 
    chosen_integers = random.sample(population, 4)
    for i in chosen_integers:
        RandomPauliXSampleVec[dim_loc * i] = 1

    RandomSampleVec = np.zeros(dim_full)
    population = range(dim_full) 
    chosen_integers = random.sample(population, 4)
    for i in chosen_integers:
        RandomPauliXSampleVec[i] = 1

    RandomSampleMatrix = np.diag(RandomPauliXSampleVec)
    RandomPauliXSampleMatrix = np.diag(RandomPauliXSampleVec)

    V1 = (np.conj(V_std).T).dot(RandomSampleMatrix.dot(V_std))
    V2 = (np.conj(V_std).T).dot(RandomPauliXSampleMatrix.dot(V_std))

    V1 = Sq_lambda_matrix.dot(V1.dot(Sq_lambda_matrix))
    V2 = Sq_lambda_matrix.dot(V2.dot(Sq_lambda_matrix))

    r_std_temp = estimated_rank(V1)
    r_x_std_temp = estimated_rank(V2)

    NumOfSamples[n] = n
    EstimatedRanks_Std[n] = r_std_temp 
    EstimatedRanks_X_Std[n] = r_x_std_temp

plt.scatter(NumOfSamples,EstimatedRanks_Std,marker = 'o',label = 'simple sampling')
plt.scatter(NumOfSamples,EstimatedRanks_X_Std,marker = 'x', label = 'Pauli X sampling')
plt.ylim(0,17)
plt.legend()
plt.show()


