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


Runs = 20
Sequence = np.arange(Runs)
Norm1 = np.zeros(Runs)
Norm2 = np.zeros(Runs)
Norm3 = np.zeros(Runs)

for n in range(Runs):

    r = 3/dim_loc
    RandomSample = []
    for i in range(dim_full):
        random_temp = random.uniform(0,1)
        if(random_temp < r):
            RandomSample.append(i)

    # np.save('IndexRandomSample.npy',RandomSample)

    # RandomSample = np.load('IndexRandomSample.npy')

    Porjector_Sum = np.zeros((dim_full,dim_full),dtype = complex)
    Bernoulli_Projector_Sum = np.zeros((dim_full,dim_full),dtype = complex)
    Gaussian_Projector_Sum = np.zeros((dim_full,dim_full),dtype = complex)
    for i in range(len(RandomSample)):
        idx = RandomSample[i]
        xi = V_std[:,int(idx)]
        bernoulli = 1 - 2*random.randint(0,1)
        gaussian = np.random.normal(0,1,1)[0]
        Projector_Sum = Porjector_Sum + mycode.projector(xi)
        Bernoulli_Projector_Sum = Bernoulli_Projector_Sum + bernoulli * mycode.projector(xi)
        Gaussian_Projector_Sum = Gaussian_Projector_Sum + gaussian * mycode.projector(xi)

    Porjector_Sum = Porjector_Sum/len(RandomSample)
    Bernoulli_Projector_Sum = Bernoulli_Projector_Sum/len(RandomSample)
    Gaussian_Projector_Sum = Gaussian_Projector_Sum/len(RandomSample)
    # print(mycode.matrix_norm(LettersProjector.dot(Porjector_Sum.dot(LettersProjector)) - LettersProjector))
    # print(mycode.matrix_norm(LettersProjector.dot(Bernoulli_Projector_Sum.dot(LettersProjector))))
    # print(mycode.matrix_norm(LettersProjector.dot(Gaussian_Projector_Sum.dot(LettersProjector))))

    Norm1[n] = mycode.matrix_norm(LettersProjector.dot(Porjector_Sum.dot(LettersProjector)) - LettersProjector)
    Norm2[n] = mycode.matrix_norm(LettersProjector.dot(Bernoulli_Projector_Sum.dot(LettersProjector)))
    Norm3[n] = mycode.matrix_norm(LettersProjector.dot(Gaussian_Projector_Sum.dot(LettersProjector)))

plt.scatter(Sequence,Norm1,label = '1')
plt.scatter(Sequence,Norm2,label = '2')
plt.scatter(Sequence,Norm3,label = '3')
plt.legend()
plt.show()