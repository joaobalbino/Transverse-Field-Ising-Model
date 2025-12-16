import numpy as np
import numba as nb
import pandas as pd

'''
Este script tem o objetivo de implementar o método de Monte Carlo Quântico (Path Integral Monte Carlo) ao modelo de Ising com campo
transversal em 1D. Esse modelo pode ser mapeado em um modelo de Ising clássico em 2D com interação anisotrópica.
A formulação de integral de caminho introduz um eixo de tempo imaginário proporcional a beta (temperatura inversa). Podemos interpretar
essa formulação como uma forma de considerar todas os possíveis caminhos do sistema no espaço de configurações.
A solução aqui apresentada se baseia neste mapeamento quântico-clássico e simulação do sistema a partir da dinâmica de uma Cadeia de Markov
Monte Carlo (MCMC) baseada no algoritmo de Metropolis-Hastings.
'''

# Precisamos especificar precisamente os tipos das variáveis que seram usadaas na classe
# para conseguir compilar just-in-time com o Numba
# Para conseguir usar dicionário como atributos da classe, precisamos inicializá-los antes

ising_spec = [
    # Inicializando todos os tipos
    ('parameters', nb.types.UniTuple(nb.float64, 6)),
    ('configs', nb.int64[:,:,:]),
    ('etot', nb.float64[:]),
    ('magtot', nb.float64[:]),
    ('magtotsq', nb.float64[:])
]


@nb.experimental.jitclass(ising_spec)
class Ising2D:
    '''
    Classe implementando o modelo de Ising 2-dimensional numa rede quadrada.
    Podemos definir interações anisotrópicas. Vamos usar essa classe para simular o modelo
    de Ising com campo transverso em 1D. Esse modelo quântico pode ser mapeado no modelo
    de Ising clássico em 2D com interações anisotrópicas.
    k1 denota a interação entre vizinhos espaciais.
    k2 denota a interação entre vizinhos no eixo do tempo imaginário.
    A rede é de tamanho N x M. Sendo N (nspins) o número de spins da cadeia quântica e M (Ny) o número de divisões do tempo imaginário.
    '''
    def __init__(self, nspins, Ny, nconfigs, k1, k2, T):
        #Optamos por um tupla com os valores para melhor integração com o Numba
        self.parameters = (nspins, Ny, nconfigs, k1, k2, T)
        #Iniciamos com uma configuração vazia
        self.configs = np.zeros((nconfigs, nspins, Ny), dtype=np.int64)
        self.etot = np.zeros(nconfigs, dtype=np.float64)
        self.magtot = np.zeros(nconfigs, dtype=np.float64)
        self.magtotsq = np.zeros(nconfigs, dtype=np.float64)


    def energy(self):
        '''
        Calcula a energia da (ou das, se nconfigs > 1) configuração e atualiza o atributo.
        A energia é dada pelo Hamiltoniado clássico.
        H_cl = -sum_ij { k1*sig_Z_(i,j)*sig_z_(i+1,j) + k2*sig_z_(i,j)*sig_z_(i,j+1) }
        '''

        # Obtendo os parâmetros a partir da classe.
        nspins = int(self.parameters[0])
        Ny = int(self.parameters[1])
        nconfigs = int(self.parameters[2])
        k1 = self.parameters[3]
        k2 = self.parameters[4]
        energies = np.zeros(nconfigs)

        summation = np.zeros(nconfigs)
        # Dispomos o eixo temporal na vertical
        for i in range(Ny):
            # O eixo espacial está na horizontal
            for j in range(nspins):
                # Definindo os vizinhos com condições de contorno periódicas
                right = (j+1) % nspins
                top = (i+1) % Ny
                # Somando cada spin s_ij com os vizinhos mais próximos
                # Note que a direção horizontal é a cadeia do problema quântico, já a direção vertical é a do tempo imaginário
                summation += self.configs[:,i,j] * (k2*self.configs[:,top,j] + k1*self.configs[:,i,right])

        #E = -J*(\sum_r \sum_d s_r s_{r+d})
        energies = -summation
        self.etot = energies
        
        return energies

    
    def magnetization(self):
        '''
        Cacula a magnetização total por sítio da configuração e atualiza o atributo.
        '''

        # A magnetização é dada pela soma total dos spins na rede M = 1/N \sum_i s_i
        nspins = int(self.parameters[0]) #nspins
        Ny = int(self.parameters[1])
        Ntot = nspins*Ny
        nconfigs = int(self.parameters[2])
        
        magtot = np.zeros(nconfigs)
        for i in range(Ny):
            for j in range(nspins):
                magtot += self.configs[:,i,j]

        magtot_persite = magtot/(Ntot)
        #self.magtot = np.abs(magtot)
        self.magtot = magtot_persite
        #return np.abs(magtot)
        return magtot_persite
        

    def magnetization_squared(self):
        '''
        Cacula a magnetização total ao quadrado por sítio da configuração e atualiza o atributo.
        '''

        #A magnetização total ao quadrado por spin é dada por M^2 = (\sum s_i / N)^2
        nspins = int(self.parameters[0]) #nspins
        Ny = int(self.parameters[1])
        Ntot = nspins*Ny
        nconfigs = int(self.parameters[2]) #nconfigs
        magtotsq = np.zeros(nconfigs)
        
        for i in range(Ny):
            for j in range(nspins):        
                magtotsq += self.configs[:,i,j]

        magtotsq_persite = (magtotsq/Ntot)**2
        
        self.magtotsq = magtotsq_persite
        return magtotsq_persite
        

    def update_internals(self):
        '''
        Atualiza todos os atributos do objeto de acordo com a configuração atual.
        '''

        if self.configs is None:
            raise TypeError('self.configs está vazio. Defina uma configuração inicial para o sistema.')
        
        self.energy()
        self.magnetization()
        self.magnetization_squared()


@nb.jit
def deltaE(isi2D, spin):
    '''
    Calcula a variação de energia entre dois estados do modelo de Ising 2D. Os estados diferem
    por apenas 1 spin flipado. Faz o cálculo para cada um dos 'walkers' presentes no objeto isi2D.

    'spin' é um array de tamanho (nconfigs, 2). Cada linha possui na primeira coluna o indice
    temporal i e o indice espacial j do spin a ser flipado.

    'isi2D' é um objeto da classe Ising2D
    '''
    #Para cada walker, calculamos um valor de dE
    dE = []

    # Carregando os parâmetros do modelo
    nspins = int(isi2D.parameters[0])
    Ny = int(isi2D.parameters[1])
    nconfigs = int(isi2D.parameters[2])
    k1 = isi2D.parameters[3]
    k2 = isi2D.parameters[4]

    # w identifica o indice do walker
    for w in range(nconfigs):
        i = spin[w,0]
        j = spin[w,1]
        # Definindo os vizinhos com condições de contorno periódicas
        right = (j+1) % nspins
        left = (j-1) % nspins
        top = (i+1) % Ny
        bottom = (i-1) % Ny
        #Cálculo das interações com os vizinhos mais próximos do spin flipado
        interactions = -1*isi2D.configs[w, i ,j]*(k2*isi2D.configs[w, top, j] + k2*isi2D.configs[w, bottom, j] + 
                                                 k1*isi2D.configs[w, i, right] + k1*isi2D.configs[w, i, left])
        
        dE.append(-2*interactions)
        
    return np.array(dE)


@nb.jit(forceobj=True, looplift=True)
def metropolis(isi2D):
    '''
    Implementação da dinâmica de Metropolis-Hastings para o modelo de Ising 2D anisotrópico.
    A função recebe um objeto da classe Ising2D e atualiza um único spin da rede de acordo com a probabilidade de aceitação adequada.

    O algoritmo deve começar propondo o flip de um único spin da rede.
    Como a probabilidade de flipar cada um dos spins é igual, basta escolher um índice i aleatoriamente no intervalo [0,L), ídem para j.

    A probabilidade de aceitação é dada por A(c'|c) = min{ 1, P(c')/P(c) }, onde P(c')/P(c) = exp(-deltaE/T), ou seja, o peso de Boltzmann.
    Após isso, geramos um número aleatório r entre [0,1) e, se r < A(c'|c), aceitamos a mudança.
    '''
    # Carregando os parâmetros do modelo
    nspins = int(isi2D.parameters[0])
    Ny = int(isi2D.parameters[1])
    walkers = int(isi2D.parameters[2]) #nconfigs

    # Observação: a temperatura do modelo clássico correspondente é diferente da temperatura
    # do modelo quântico. A temperatura T aqui usada é dada por T' = 1/(T*M) 
    T = isi2D.parameters[5]
    
    # Escolhemos um spin aleatório na rede para cada walker
    i_flip = np.random.randint(Ny, size=(walkers,1))
    j_flip = np.random.randint(nspins, size=(walkers,1))
    flip_idx = np.concatenate((i_flip, j_flip), axis=1)
    
    # Calcumantos deltaE para cada walker
    dE = deltaE(isi2D, spin=flip_idx)
    A = np.minimum( 1, np.exp(-dE/T) )
    # Geramos um número aleatório r para cada walker e verificamos se é aceito
    r = np.random.random(walkers)
    accepted = ( r < A )
    
    # Fazendo o flip dos spins que cumprirem o critério
    for w in range(walkers):
        if accepted[w]:
            isi2D.configs[w][flip_idx[w,0], flip_idx[w,1]] *= -1
            
    # Retornando a taxa de aceitação e os spins flipados
    return accepted, flip_idx


# A função monte_carlo_markov_chain irá aplicar a função metropolis ao objeto Ising2D um número nsweeps de vezes
# Vamos lembrar de coletar dados ao final de cada sweep, para isso, iremos converter o estado final do sistema em um número inteiro
# e guardar o número correspondente num array

@nb.jit(forceobj=True, looplift=True)
def monte_carlo_markov_chain(isi2D, nsweeps, measure_time):
    '''
    Implementação de uma Cadeia de Markov de Monte Carlo onde a atualização do sistema é dada pela dinâmica de Metropolis-Hastings.
    A cada sweep da MCMC, fazemos N=LxL iterações do algoritmo de Metropolis-Hastings. O número total de sweeps é o input 'nsweeps' da função.
    O modelo simulado pela MCMC é o modelo de Ising 2-dimensional, dado pelo objeto isi2D, da classe Ising2D, que é passado como input da função.
    A função retorna uma tupla com números medições dos estados correspondentes ao final de cada 'sweep' da cadeia.
    
    output = energies, mag, mag_sqrd
    
    energies: energia total
    mag: magnetização por sítio
    mag_sqrd: magnetização ao quadrado por sítio
    '''

    # Obtendo os parâmetros do modelo
    nspins = int(isi2D.parameters[0])
    Ny = int(isi2D.parameters[1])
    Ntot = nspins*Ny
    walkers = int(isi2D.parameters[2])
    T = isi2D.parameters[5]

    # vamos fazer medições do estado do modelo ao fim de cada 'sweep'
    energies = []
    mag = []
    mag_sqrd = []

    for sweep in range(nsweeps):
        # Em cada sweep, fazemos N=nspinsxNy iterações, ou seja, tentamos flipar, na média, todos os spins da rede
        for step in range(nspins*Ny):
            # Flipamos os spins segundo as probabilidades de aceitação
            acc, flip = metropolis(isi2D)

        if sweep % measure_time == 0:
            #Fazemos medições a cada measure_time sweeps
            isi2D.update_internals()
            energies.append(isi2D.etot)
            mag.append(isi2D.magtot)
            mag_sqrd.append(isi2D.magtotsq)

    return energies, mag, mag_sqrd


def calculate_classical_parameters(J, h, T, M):
    '''
    Função para calcular os valores das interações k1 e k2 do modelo de Ising clássico 2D
    que corresponde ao modelo de Ising quântico com campo transversal em 1D.
    Também calcula epsilon = beta/M.
    A correspondência é devido à decomposição de Trotter.
    J: interação de Ising
    h: campo transversal (direção x)
    T: temperatura do modelo quântico
    Ny: número de divisões no eixo de expansão (tempo imaginário)
    A notação segue das aulas do curso Quantum Many-Body Physics do PSI (disponível em https://pirsa.org/c15078?page=0)
    Note que epsilon = beta/M tem interpretação de intervalo do tempo imaginário ou de temperatura inversa do modelo clássico.
    '''
    beta = 1/T # Fazemos kb=1
    epsilon = beta/M
    k1 = epsilon*J
    k2 = -(1/2)*np.log(np.tanh(epsilon*h))

    return epsilon, k1, k2


if __name__=='__main__':
    # Vamos manter sempre um tempo de equilibração de 400 sweeps reservados
    # e deixar o tempo de medição como m=4 (fazer medidas a cada 4 sweeps)
    # se quisermos 500 medidas com 500 walkers, teremos que realizar pelo menos 4*500 sweeps
    # então o total de sweeps será 2400

    print('AVISO: Execução bastante demorada.')
    
    import time
    
    # Vamos definir um espaço de parâmetros e realizar as medidas
    J = 1.0
    T = 0.1
    
    h_space = 10**np.linspace(-1.5, 1.5, num=15)
    L_space = np.array([8, 12, 16, 20])
    
    data = {'L':[], 'h':[], 'Mz':[], 'Mz2':[]}
    
    for L in L_space:
        print(f'Iniciando a execução para L={L}')
        ti = time.time()
        for i in range(len(h_space)):
            h = h_space[i]
            # Calculando os parâmetros do modelo clássico correspondente
            eps, k1, k2 = calculate_classical_parameters(J=J, h=h, T=T, M=L)
    
            # Definindo o modelo de Ising2D com os parâmetros apropriados
            isi2D = Ising2D(nspins=L, Ny=L, nconfigs=500, k1=k1, k2=k2, T=eps)
            isi2D.configs = np.random.choice([-1,1], size=(500, L, L))
    
            # Iniciando a cadeia de Markov
            energies, mag, mag_sqrd = monte_carlo_markov_chain(isi2D, nsweeps=2400, measure_time=4, first_measure=400)
            # Vamos calcular a média entre os diferentes walkers excluindo os primeiros 400 passos
            Mz = np.mean(mag)
            Mz2 = np.mean(mag_sqrd)
            data['Mz'].append(Mz)
            data['Mz2'].append(Mz2)
            data['h'].append(h)
            data['L'].append(L)
        tf = time.time()
        print(f'Tempo de execução total para L={L}: {tf-ti}s')
    
    df = pd.DataFrame(data)
    df.to_csv('~/met-comp-2025-2/final_project/data/qmc_data.csv')

    import matplotlib.pyplot as plt
    plt.style.use('ggplot')

    fig, axs = plt.subplots(2,1, sharex=True)
    
    L_space = df['L'].unique()
    h_space = df['h'].unique()
    
    for L in L_space:
        Mz = df['Mz'][ df['L']==L ].to_numpy()
        Mz2 = df['Mz2'][ df['L']==L ].to_numpy()
        axs[0].plot(h_space, Mz2, label=f'L={L}', marker='o')
        axs[0].set_ylabel('Mz2')
        axs[0].grid(True)
        chi_L = L*(Mz2 - np.abs(Mz)**2)
        axs[1].plot(h_space, chi_L, label=f'L={L}', marker='o')
        axs[1].set_ylabel('Mz2')
        axs[1].grid(True)
        axs[1].set_xlabel('h')
        axs[1].set_xscale('log')
    plt.legend()
    fig.suptitle('<Mz^2> e Susceptibilidade x campo trans. h')
    fig.savefig('Figures/qmc_plots.png')