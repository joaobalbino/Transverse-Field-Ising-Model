#import h5py
from numpy import mean, std, var, arange, ceil, floor, log, exp, sqrt, random, linspace, absolute, inf, isinf, isnan, array
from scipy.optimize import curve_fit
from collections import defaultdict
from pandas import DataFrame

def autocorrelation(data,tmax=20, warmup=10, verbose=True):
    '''
    Calculates the autocorrelation function and estimates the autocorrelation time of a given observable.

    Args:
      data (array): dictionary carrying the MC data (keys are observables mean and std).
      warmup (int): initial sweeps (before equilibration) to discard.
      tmax (int): maximum MC time for computation of auto-correlation function.
      verbose (bool): whether print or be quiet.

    Returns:
      autocorr_time (dict): dictionary with the autocorrelation times for the input obervables.
    '''
    autocorr_time={}
    avg,var,phi_t=0,0,[]

    for item in data.keys():
        if ( (not item.endswith('_err')) & (item != 'acceptance') ):
            
            # Computes mean and variance of observable
            avg=mean(data[f'{item}'])
            var=len(data[f'{item}'])*std(data[f'{item}'])**2
            if var == 0:
                var=1
            # Computes autocorrelation time of observable
            phi_t=[sum((data[f'{item}']-avg)*(data[f'{item}'][0:]-avg))/var] # Already has term with t=0
            for t in arange(1,tmax):
                phi_t.append(sum((data[f'{item}'][:-t]-avg)*(data[f'{item}'][t:]-avg))/var)

            # Autocorrelation time as the (discrete) integral of phi_t for t in [0,inf].
            autocorr_time[item]=sum(phi_t)
            if verbose:
                print(f"Estimate of {item}'s autocorrelation time: {autocorr_time[item]} MC steps")

    if verbose:
        print('\n')
        
    return autocorr_time


def error_direct(corrdata, tau, verbose):
    '''Direct estimate of the standard deviation of an autocorrelated walk -- see section 3.4.1 of book by Newman and Barkema 
       "Monte Carlo methods in Statistical Physics", Oxford 2001. 

       Provided that the autocorrelation time is much larger than the unit time (i.e. the time interval at which we make MC 
       measurements), then the standard deviation is given by (needs the autocorrelation time) 

       $\sigma = \sqrt{ frac{2 \tau}{t_{max}} (\overline{m^2} - \overline{m}^2)}$,

       where $m$ is the observable (while $\overline{m^2} - \overline{m}^2$ is its variance before accounting for autocorrelation),
       $\tau$ is the autocorrelation time and $t_{max}$ is the lenght of the MC walk (after equilibration).

    Args:
      corrdata (array): array with autocorrelated data (without warmup part)..
      tau (float): autocorrelation time.
      verbose (bool): whether print or be quiet.

    Returns:
      std (float): corrected standard deviation.
    '''
    if tau<10:
        if verbose:
            print(f"WARNING: The autocorrelation time is not much bigger than the measurement time: actime={tau}.")
        return -1
    else:
        return sqrt(2*tau*var(corrdata)/len(corrdata))


def error_blocking(corrdata,outfig=None):
    '''Implements the blocking method to estimate the standard deviation of a autocorrelated time series -- see section 3.4.2 of 
       book by Newman and Barkema "Monte Carlo methods in Statistical Physics", Oxford 2001.

       For a given block size divides the data into blocks. Then takes the mean inside each block. Finally computes the standard
       deviation between the means of the blocks. Repeat for increasing block size.
    
       The estimate of the standard deviation will be the estimate obtained for the large block size. Notice however that for 
       increasing block size the estimated STD oscillates quite a lot. Therefore we choose to fit the STD esimates (for each size)
       to a $f(x)=a-b/x$ and take the $x \to \infty$ value, $a$.

    Args:
      corrdata -- numpy array with autocorrelated data (without warmup part).
      outfig -- where to store the plot of estimated STD in terms of block size.
    Returns:
      std -- corrected standard deviation.
    '''
    # Loops over block size, slicing the data, computing the mean for each block and taking the STD over blocks.
    data={'bsize':[],'std':[]}
    for b in linspace(1,(len(corrdata)+1)/3,5).astype(int):
        x=int(floor(len(corrdata)/b))
        y=mean(corrdata[len(corrdata)-b*x:].reshape(-1,b),axis=1) # corrdata is cut to be reshapable
        data['bsize'].append(b)
        data['std'].append(std(y)/sqrt(len(y)-1))

    # Fitting function that will allow for the extraction of the STD estimate (in the limit of bsize->inf)
    def func(x, a, b):
        return a - b/x
    
    popt, pcov = curve_fit(func, data['bsize'][1:], data['std'][1:])

    if outfig is not None: # Plots data points (i.e. STD over blocks for different block sizes) and fitted function
        from pandas import DataFrame
        import matplotlib.pyplot as plt
        df=DataFrame(data)
        df.plot(x='bsize',y='std',marker='o',linestyle='none')
        x=df['bsize'].tolist()
        x=linspace(x[0],x[-1]+100,51)
        plt.plot(x,func(x,popt[0],popt[1]),c='r',label='fit')
        plt.xlabel('Block size')
        plt.ylabel('STD estimate')
        plt.savefig(outfig)

    return popt[0]


def error_bootstrap(corrdata,nresamples=1000,resample_square=False,const=1):
    '''Implements the bootstrap method to estimate the standard deviation of a autocorrelated time series -- see section 3.4.3 of 
       book by Newman and Barkema "Monte Carlo methods in Statistical Physics", Oxford 2001.

       In this resampling method we start by randomly picking N elements from the N-sized list of measurements (allow for duplicates;
       ~1-1/e~63% will be duplicates) and compute the mean estimate (of the observable of interest) for this set. We repeat these steps
       several times and then take the standard deviation of the mean estimates. For a large enough number of (re)samples the STD 
       estimate will approach the real one.

    Args:
      corrdata -- numpy array with autocorrelated data (without warmup part).
      nresamples -- number of resamples to do.
      resample_square -- if True, also resamples the data squared (defaul:False)
      const -- constant to multiply the data (default:1)
    Returns:
      sig -- corrected standard deviation.
    '''
    N=len(corrdata)
    # Draws nresamples new samples, each with N elements (allowing repetitions)

    x=random.choice(corrdata,size=(nresamples,N))
    # Estimates the mean for each sample and then computes the std for those estimates 
    sig=std(mean(x,axis=1)) # There is no factor of 1/(nresamples-1) because these are no new measurements
    if resample_square==True:
        z=[]
        z.append(const*(mean(x**2,axis=1)-mean(x,axis=1)**2))
        if mean(x**2,axis=0).all()==mean(x,axis=0).all()**2:
            if verbose:
                print('all the same value')
        
        sig=std(z)
    return sig


def error_jacknife(corrdata,tau_estimate):
    '''Implements the jacknife method to estimate the standard deviation of a autocorrelated time series -- see section 3.4.4 of 
       book by Newman and Barkema "Monte Carlo methods in Statistical Physics", Oxford 2001.

       We start by choosing N independent measurements from the autocorrelated time series (eg., separated by ~2*tau; we need to 
       know the autocorrelation time). Then compute the average over these N independent measurements, remove the first measurement
       and average over the N-1 remaining ones, obtaining c_1. We then repeat the last step another N-1 times so that we have N 
       c_i's corresponding to the N independent measurements. Finally we estimate $\sigma$ as $\sigma = \sqrt{ \sum_i (c_i-c)^2 }$
       where $c$ is the estimate of the observable using all the data.

    Args:
      corrdata -- numpy array with autocorrelated data (without warmup part).
      tau_estimate -- estimate of the autocorrelation time.
    Returns:
      sig -- corrected standard deviation.
    '''
    if tau_estimate >0:
        indpdata=corrdata[::2*int(ceil(tau_estimate))]
    else:
        indpdata=corrdata[::2*1]
    N=indpdata.shape[0]
    c=mean(indpdata)
    cis=(c*N-indpdata)/(N-1)
    sig=sqrt(sum((cis-c)**2))
    return sig


def analyze_sequence(x):
    '''Computes mean(x) and std(x)/sqrt(len(x)).'''
    return mean(x, axis=0), std(x, axis=0)/sqrt(len(x))


def std_estimates(data, warmup=10, tmax=20, verbose=True):
    '''
    Gives the estimates of the STD of autocorrelated MC walks using the different methods above.

    Args:
      data (dict): dictionary with the MCMC measurements for a set of observables.
      warmup (int): number of sweeps to ignore at the beginning.
      tmax (int): maximum sweeps for autocorrelation calculation.
      verbose (bool): whether print or be quiet.

    Returns:
    '''

    #import matplotlib.pyplot as plt
    #plt.plot([i for i in range(len(data['energy']))],data['energy'])
    #plt.show()
    #
    #for tmax in arange(40,250,10):
    #    etot_actime=autocorrelation(data,tmax=tmax,warmup=100)

    #warmups,indices,actimes=mbar_method(infile=infile,observables=observables)
    actimes=autocorrelation(data,tmax=tmax,warmup=warmup,verbose=verbose)
    errors={'std_bare':[],'std_direct':[],'std_blocking':[],'std_bootstrap':[],'std_jacknife':[]}
    observables = [ item for item in data.keys() if ( (not item.endswith('_err')) & (item != 'acceptance') ) ]
    if verbose:
        print('Observables:', observables)
    #etot_actime=autocorrelation(infile=infile,observables=['etot'],tmax=80,warmup=warmup)
    for obs in observables:
        # Direct method to compute STD of autocorrelated walk
        wm=warmup
        act=int(ceil(actimes[obs]))
        # Uncorrected (for correlation) STD of walk
        errors['std_bare'].append(std(array(data[obs][wm:]))/sqrt(len(data[obs][wm:])))
        # Direct method to compute STD of autocorrelated walk
        errors['std_direct'].append(error_direct(array(data[obs][wm:]), act, verbose=verbose))
        # Blocking method to compute STD of autocorrelated walk
        errors['std_blocking'].append(error_blocking(array(data[obs][wm:])))
        # Bootstrap method to compute STD of autocorrelated walk
        errors['std_bootstrap'].append(error_bootstrap(array(data[obs][wm:]),nresamples=100))
        # Jacknife method to compute STD of autocorrelated walk
        errors['std_jacknife'].append(error_jacknife(array(data[obs][wm:]), act))
    df=DataFrame(errors,index=observables)
    if verbose:
        print(f'STD estimates',df)

    return df

    
#if __name__=='__main__':
    # Tests the methods computing the STD of autocorrelated MC walks
    #test_std_estimates('./workflow/data/J1.0_h0.0_T10.0/S30/metropolisMC.hdf5',observables=['etot','magtot'])
    # Tests the method estiamting the warmup time
    #estimate_warmup(infile='./data/metropolisMC.hdf5',observables=['etot','magtot'])
    #mbar_method('./workflow/data/J1.0_h0.0_T30.0/S50/metropolisMC.hdf5',observables=['etot','magtot'])
    #estimate_warmup('./workflow/data/J1.0_h0.0_T30.0/S50/metropolisMC.hdf5',observables=['etot','magtot'])
