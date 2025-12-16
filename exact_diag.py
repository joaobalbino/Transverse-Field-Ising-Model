import numpy as np

'''
Este script tem o objetivo de implementar a diagonalização exata do modelo de Ising com campo transverso.
'''

def makeHilbertBasis(L):
    '''
    Cria uma lista com os estados da base do espaço de Hilbet. Cada estado é uma sequência de 0's e 1's.
    '''
    # A dimensão do espaço de Hilbert é 2^L
    num_states = 2**L
    # Cada um dos estados pode ser codificado como uma sequência de 0's e 1's
    basis = []
    for i in range(0, 2**L):
        binary = np.binary_repr(i, width=L)
        state = [int(i) for i in binary]
        basis.append(state)

    return np.array(basis)


def Sz(state, i):
    '''
    Sz = 1/2 * [[1, 0],
                [0, -1]]
    Quando a posição i do estado tem valor 1, sz_i vale 1/2.
    Quando a posição i do estado tem valor 0, sz_i vale -1/2. Ou seja, sempre somamos -1/2.
    Aplica o operador operador Sz ao spin 'i' do vetor de estado 'state'.
    Retorna o valor do spin na primeira entrada do output e o estado na segunda entrada.
    Como estamos escrevendo a base do espaço de Hiberto como a base de auto-estados de Sz,
    os estados em que aplicamos Sz ficam inalterados.
    '''
    #sz_i = state[i] - 0.5

    # NO CASO DE USARMOS PAULI_Z EM VEZ DE S_Z
    if state[i] == 1:
        sz_i = 1
    else:
        sz_i = -1
        
    return sz_i, state


def SzSz(state, i, j):
    '''
    Sz = 1/2 * [[1, 0],
                [0, -1]].
    Quando a posição i do estado tem valor 1, sz_i vale 1/2.
    Quando a posição i do estado tem valor 0, sz_i vale -1/2. Ou seja, sempre somamos -1/2.
    Calcula o valor da interação entre os spins i e j de um determinado estado 'state'.
    '''
    #sz_i = state[i] - 0.5
    #sz_j = state[j] - 0.5
    # NO CASO DE USARMOS PAULI_Z EM VEZ DE S_z
    sz_i = Sz(state, i)[0]
    sz_j = Sz(state, j)[0]

    return sz_i*sz_j


def Sx(state, i):
    '''
    Sx = 1/2 * [[0, 1],
                [1, 0]]
    Aplica o operador Sx ao spin 'i' do vetor de estado 'state'.
    Note que Sx = S_plus + S_minus (operadores escada). No caso S=1/2 e na base de Sz,
    o efeito de Sx é de flipar o spin.
    Ou seja, Sx|down> = 1/2|up> e Sx|up> = 1/2|down>
    O output da função é 1/2 na primeira entrada e o spin resultante na segunda entrada.
    '''
    new_state = np.copy(state)
    if state[i] == 0:
        new_state[i] = 1
    else:
        new_state[i] = 0

    #return 0.5, new_state
    # NO CASO DE USARMOS PAULI_X EM VEZ DE S_X
    return 1, new_state


def makeTFIMHamiltonian(J, h, L):
    '''
    Função para gerar a matriz Hamiltoniana para o modelo de Ising com campo transverso.
    H é dado por
    H = -J * sum_i { Sz_i * Sz_{i+1} } - h * sum_i { Sx_i }
    Construímos a matriz calculando explicitamente os elementos de matriz na base de auto-estados
    de Sz. Ou seja H_ij = < psi_i | H | psi_j >
    '''
    # Primeiro geramos a base de estados no qual a matriz será escrita. Escolhemos
    # os auto-estados de Sz.
    basis = makeHilbertBasis(L)

    # Vamos aplicar SzSz em cada estado, como a base é de auto-estados de Sz
    # esses termos correspondem à diagonal da matriz
    diagonal = np.zeros(2**L)

    # iteramos em todos os estados do espaço de Hilbert
    for i in range(2**L):
        ising_interaction = 0
        # para cada estado, iteramos em todos os sítios
        for j in range(L):
            ising_interaction += SzSz(basis[i], j, (j+1)%L)
        # o resultado das interações para cada estado corresponde à entrada diagonal    
        diagonal[i] = ising_interaction

    # Agora podemos usar a diagonal para definir a matriz
    H = np.diag(-J*diagonal)

    # Vamos calcular agora os termos fora da diagonal, dados pela ação de Sx em cada estado
    for i in range(2**L):
        # novamente iteramos em cada estado e em cada sítio
        for j in range(L):
            val, new_state = Sx(basis[i], j)
            # perceba que o novo estado é um dos estados da base ortonormal (algum |psi_k>
            # então essa interação fará uma contribuição ao elemento de matriz <psi_i | H | psi_k>
            # para descobrir qual |psi_k> foi gerado por Sx, basta convertemos o binário new_state
            # o valor na base decimal será o k
            k = np.dot( new_state, 2**np.arange(L-1, -1, -1) )
            H[i, k] -= h*val

    return H


def Sxi_ExpectValue(state):
    '''
    Calcula o valor esperado *por sítio* de Sx em um vetor de estado |psi>.
    A aplicação de Sx em um spin de um vetor escrito na base de auto-estados de Sz irá causar um flip
    no spin. Isso fará com que o vetor de estado seja projetado para outro estado da base.
    Então precisamos calcular <psi|Sx|psi> considerando isso.
    <Sx_i> = 1/L * <psi|sum_i Sx_i|psi>
    '''
    # O tamnho do vetor de estado sera 2**L, que é o tamnho do espaço de Hilbert
    hilbert_size = len(state)
    L = int(np.log2(hilbert_size))
    basis = makeHilbertBasis(L)

    # |psi_new> = 1/L * sum_i { Sx_i|psi> }
    psi_new = np.zeros(hilbert_size)
    # Vamos iterar em todos os estados da base
    for i in range(hilbert_size):
        # Também iterando em todos os sítios
        for j in range(L):
            val, new_state = Sx(basis[i], j)
            # k corresponde ao i-ésimo estado da base
            k = np.dot( new_state, 2**np.arange(L-1, -1, -1) )
            psi_new[k] += val*state[i]/L

    # Finalmente o valor esperado será dado por
    return np.vdot(state, psi_new)


def Szi_ExpectValue(state):
    '''
    Calcula o valor esperado *por sítio de Sz para um vetor de estado |psi>.
    Como os nossos vetores de estado estão escritos na base de auto-estados de Sz, precisamos
    apenas somar os quadrados dos coeficientes do vetor de estado multiplicados pelo auto-valor
    +1/2 ou -1/2 para estados up ou down e dividir por L.
    M = 1/L * sum_i <psi| Sz_i |psi>
    '''
    # O tamanho do vetor de estado será 2**L
    hilbert_size = len(state)
    L = int(np.log2(hilbert_size))
    basis = makeHilbertBasis(L)

    M = 0
    for i in range(hilbert_size):
        # magnetização para cada estado possível
        mag_i = 0
        for j in range(L):
            #mag_i += (state[i]**2 * (basis[i][j] - 0.5))/L
            # NO CASO DE USARMOS PAULI_Z EM VEZ DE S_Z
            mag_i += (state[i]**2 * Sz(basis[i], j)[0])/L

        # somamos o valor absoluto da magnetização por sítio
        # com pesos dados pelos quadrados dos coeficientes da função de onda
        M += np.abs(mag_i)

    return M
    

if __name__ == '__main__':
    import pandas as pd

    # Estamos considerando uma gama de valores de h para observar o comportamento do modelo
    h_space = 10**np.linspace(-2, 2, num=20)
    # Também vamos considerar tamanhos maiores do sistema e ver como as variáveis
    # mudam quando se aproximam do limite termodinâmico
    N_space = np.arange(2, 11)
    
    data = {'N':[], 'h':[], 'Mz':[], 'Mx':[]}

    print('Correndo a diagonalização exata do sistema...')
    # Obtendo as soluções do sistema para o conjunto de valores dos parâmetros
    for N in N_space:
        for i in range(len(h_space)):
            h = h_space[i]
            H = makeTFIMHamiltonian(J=1.0, h=h, L=N)
            vals, vecs = np.linalg.eigh(H)
            # Estamos interessados principalemente do estado fundamental do sistema
            groundstate = vecs[:, 0]
            data['Mz'].append(Szi_ExpectValue(groundstate))
            data['Mx'].append(Sxi_ExpectValue(groundstate))
            data['h'].append(h)
            data['N'].append(N)
            
    print('Diagonalização finalizada.')
    
    # Vamos guardar os resultados no DataFrame
    df = pd.DataFrame(data)
    df.to_csv('data/ed_data.csv')

    import matplotlib.pyplot as plt
    from utils.ed_plots import plot_ed_magnetization, plot_ed_grad_magnetization

    print('Gerando figuras dos resultados...')
    fig1, axs1 = plt.subplots(2, 1, sharex=True)
    plot_ed_magnetization(df, fig1, axs1)
    fig1.savefig('Figures/ed_magnetization.png')

    fig2, axs2 = plt.subplots(2, 1, sharex=True)
    plot_ed_grad_magnetization(df, fig2, axs2)
    fig2.savefig('Figures/ed_gradient_magnetization.png')
    
    print('Plots finalizados.')
