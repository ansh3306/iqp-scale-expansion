import sys; sys.path.insert(0,'.')
import numpy as np, itertools
from qk import states, kern, grid
rng=np.random.default_rng(1)

# ---- (1) smallest nonzero singular value of signed paths ----
print("== a_n: min nonzero singular value over {0,+-1}^(n-1) tridiagonal zero-diagonal A vs 2 sin(pi/(2(n+1))) and 2/(n+1)")
def minnz(M):
    s=np.linalg.svd(M,compute_uv=False); s=s[s>1e-9]; return s.min() if len(s) else None
for n in range(2,12):
    best=1e9
    for pat in itertools.product([-1,0,1],repeat=n-1):
        if not any(pat): continue
        M=np.zeros((n,n))
        for j,v in enumerate(pat): M[j,j+1]=M[j+1,j]=v
        m=minnz(M); best=min(best,m)
    print(n,'a_n=%.6f  2sin(pi/(2(n+1)))=%.6f  2/(n+1)=%.6f  ok(a_n>=2/(n+1)):%s'%(best,2*np.sin(np.pi/(2*(n+1))),2/(n+1),best>=2/(n+1)-1e-9))
print("== a'_n over {-2..2}^(n-1) (superset of achievable) vs 4^(1-n)")
for n in range(2,9):
    best=1e9
    for pat in itertools.product([-2,-1,0,1,2],repeat=n-1):
        if not any(pat): continue
        M=np.zeros((n,n))
        for j,v in enumerate(pat): M[j,j+1]=M[j+1,j]=v
        best=min(best,minnz(M))
    print(n,"a'_n=%.6f  4^(1-n)=%.3e  (n+1)*a'_n=%.3f"%(best,4.0**(1-n),(n+1)*best))

# ---- helpers for n=3 exact finite-scale checks ----
def Amat(z,w,n):
    A=np.zeros((n,n))
    for j in range(n-1):
        A[j,j+1]=A[j+1,j]=0.5*(z[j]*z[j+1]-w[j]*w[j+1])
    return A
n=3; alpha,beta=0.5,0.25
G=grid(n); S=list(range(len(G)))
quads=list(itertools.product(S,repeat=4))
def Q0(beta_pos=True):
    out=[]
    for a,b,c,d in quads:
        z,w,p,q=G[a],G[b],G[c],G[d]
        if np.any(z-w+p-q!=0): continue
        if beta_pos and np.any(Amat(z,w,n)+Amat(p,q,n)!=0): continue
        out.append((a,b,c,d))
    return out
Q=Q0(True); print("\n|Q0(beta)| n=3:",len(Q),"(expected 136)")
# G_infty
def Ginf(xs):
    N=len(xs); M=np.zeros((N,N),dtype=complex)
    for (a,b,c,d) in Q:
        z,w=G[a],G[b]; A=Amat(z,w,n); u=alpha*(z-w)
        ph=np.array([u@x+beta*x@A@x for x in xs])      # Delta_zw(x_i)
        M+=np.exp(1j*(ph[:,None]-ph[None,:]))
    return M/16**n
xs=rng.normal(size=(5,n)); Gi=Ginf(xs)
print("G_inf imag max %.2e ; diag %.6f (|Q0|/16^n=%.6f); min eig %.3e"%(np.abs(Gi.imag).max(),Gi.real[0,0],len(Q)/16**n,np.linalg.eigvalsh(Gi.real).min()))
a=rng.normal(size=5); pred=a@Gi.real@a
sig=60.0; M=600000
X=rng.normal(0,sig,size=(M,n)); St=states(xs,alpha,beta); K=kern(states(X,alpha,beta),St)   # M x 5
f=K@a; print("alpha^T G_inf alpha = %.5f ;  MC E[f^2] at sigma=60 = %.5f +- %.5f"%(pred,np.mean(f**2),np.std(f**2)/np.sqrt(M)))
# exact E[K_i K_j] limit entry
print("G_inf[0,1]=%.5f ; MC E[K0 K1]=%.5f +- %.5f"%(Gi.real[0,1],np.mean(K[:,0]*K[:,1]),np.std(K[:,0]*K[:,1])/np.sqrt(M)))
# lower bound on E f^2 etc: Cauchy-Schwarz bound
print("CS bound N*|a|^2*|Q0|/16^n = %.5f"%(5*np.sum(a**2)*len(Q)/16**n),"(must be >= alpha^T G alpha)")

# ---- (3) exact finite-scale second/first moment for isotropic sigma-tilde vs MC ----
def exact_moments(x,sig):
    I=np.eye(n)
    # first moment
    EK=0j
    for a_,b_ in itertools.product(S,repeat=2):
        z,w=G[a_],G[b_]; A=Amat(z,w,n); u=alpha*(z-w)
        EK+=cexp(u,A,sig,x)
    EK/=4**n
    EK2=0j
    for (a_,b_,c_,d_) in quads:
        z,w,p,q=G[a_],G[b_],G[c_],G[d_]
        A=Amat(z,w,n)+Amat(p,q,n); u=alpha*(z-w+p-q)
        EK2+=cexp(u,A,sig,x)
    return EK.real,(EK2/16**n).real
def cexp(u,A,sig,x):
    # phase at x_i: +i(u.x + beta x^T A x); expectation of exp(-i(u.X+beta X^T A X)), X=sig*Z
    ev,V=np.linalg.eigh(beta*sig**2*2*A)    # I+ i*2*beta*sig^2*A
    ut=sig*(V.T@u)
    lam=1+1j*ev
    det_term=np.prod(lam**-0.5)             # principal branch, Re(lam)=1>0
    quad=np.sum(ut**2/lam)
    return det_term*np.exp(-0.5*quad)*np.exp(1j*(u@x+beta*x@Amat_from(A)@x)) if False else det_term*np.exp(-0.5*quad)*np.exp(1j*(u@x+beta*(x@A@x)))
x0=rng.normal(size=n); S0=states(x0[None,:],alpha,beta)
print("\nsigma  exact E[K]  MC E[K]   | exact E[K^2]  MC E[K^2] | limit E[K^2]=%.6f, 2^-n=%.6f"%(len(Q)/16**n,2.0**-n))
for sig in [1.0,2.2,5.0,10.0]:
    ex1,ex2=exact_moments(x0,sig)
    X=rng.normal(0,sig,size=(400000,n)); Kk=kern(states(X,alpha,beta),S0)[:,0]
    print("%5.1f  %.6f  %.6f+-%.1e | %.6f  %.6f+-%.1e"%(sig,ex1,Kk.mean(),Kk.std()/np.sqrt(len(Kk)),ex2,np.mean(Kk**2),np.std(Kk**2)/np.sqrt(len(Kk))))
