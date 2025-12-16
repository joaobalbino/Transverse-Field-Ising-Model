import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

plt.style.use('ggplot')

'''
Este script contêm funções que geram plots para a diagonalização exata do modelo de Ising com campo transverso.
'''

def plot_ed_magnetization(df, fig, axs):
    N_space = df['N'].unique()
    h_space = df['h'].unique()
    
    for N in N_space:
        Mz_array = df['Mz'][ df['N']==N ].to_numpy()
        Mx_array = df['Mx'][ df['N']==N ].to_numpy()
        axs[0].plot(h_space, Mz_array, label=f'N={N}', marker='x')
        axs[0].set_ylabel('Mz')
        axs[0].grid(True)
        axs[1].plot(h_space, Mx_array, label=f'N={N}', marker='x')
        axs[1].set_ylabel('Mx')
        axs[1].set_xlabel('h')
        axs[1].set_xscale('log')
        axs[1].grid(True)
    
    fig.suptitle('Magnetização x campo transversal h')
    plt.legend()


def plot_ed_grad_magnetization(df, fig, axs):
    N_space = df['N'].unique()
    h_space = df['h'].unique()
    
    for N in N_space:
        Mz_array = df['Mz'][ df['N']==N ].to_numpy()
        Mx_array = df['Mx'][ df['N']==N ].to_numpy()
        Mz_grad = np.gradient(Mz_array)
        Mx_grad = np.gradient(Mx_array)
        Mz_grad_argmin = np.argmin(Mz_grad)
        Mx_grad_argmax = np.argmax(Mx_grad)
        axs[0].plot(h_space, Mz_grad, marker='x')
        axs[0].set_ylabel(r'$ \partial Mz / \partial h$')
        axs[0].grid(True)
        axs[1].plot(h_space, Mx_grad, label=f'N={N}', marker='x')
        axs[1].set_ylabel(r'$ \partial Mx / \partial h$')
        axs[1].set_xlabel('h')
        axs[1].set_xscale('log')
        axs[1].grid(True)
    
    axs[0].vlines(h_space[Mz_grad_argmin], ymin=-0.3, ymax=0.01, color='red',
                     linestyle='dashed', label=r'$h_c=$'+str(round(h_space[Mz_grad_argmin], 2)))
    axs[1].vlines(h_space[Mx_grad_argmax], ymin=-0.01, ymax=0.3, color='red',
                     linestyle='dashed')
    axs[0].legend()
    fig.suptitle('Derivadas da magnetização x campo transversal h')
    plt.legend()