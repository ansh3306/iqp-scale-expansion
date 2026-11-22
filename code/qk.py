import numpy as np, itertools
def grid(n):
    return np.array(list(itertools.product([1.0,-1.0],repeat=n)))
_G={}
def states(X,alpha,beta,Sigma=None):
    n=X.shape[1]
    if n not in _G:
        G=grid(n); _G[n]=(G,G[:,:-1]*G[:,1:])
    G,GG=_G[n]
    Z=X if Sigma is None else X/(Sigma+1e-12)
    ph=alpha*Z@G.T+beta*(Z[:,:-1]*Z[:,1:])@GG.T
    return np.exp(-1j*ph)/np.sqrt(2.0**n)
def kern(A,B):
    ov=A@B.conj().T
    return ov.real**2+ov.imag**2
def krr(Ktr,Kte,y,lam=1e-3):
    N=len(y); a=np.linalg.solve(Ktr+N*lam*np.eye(N),y); return Kte@a
