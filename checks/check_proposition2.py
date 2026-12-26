"""Proposition 2 for rank-one projections: null = {sigma : diag(sigma) in Q}, Q a segment. Checks legality, the optimality
certificate and that no sampled legal bet grows faster than the claimed optimum."""
import numpy as np, time
from scipy.optimize import minimize_scalar
rng=np.random.default_rng(5); t=time.time()
def dm(d):
    G=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)); r=G@G.conj().T; r/=np.trace(r).real; return .98*r+.02*np.eye(d)/d
worst=[0,0,0,0]; best=-1e9
for it in range(600):
    d=int(rng.integers(2,5)); rho=dm(d); p=np.diag(rho).real; q1,q2=rng.dirichlet(np.ones(d)*2,2)*.96+.04/d
    s=minimize_scalar(lambda s:-(p*np.log((1-s)*q1+s*q2)).sum(),bounds=(0,1),method='bounded',options={'xatol':1e-12}).x
    s=min((0.,1.,s),key=lambda s:-(p*np.log((1-s)*q1+s*q2)).sum()); q=(1-s)*q1+s*q2; e=p/q
    D=np.subtract.outer(e,e); L=np.where(abs(D)<1e-9,1/np.sqrt(np.outer(e,e)),np.subtract.outer(np.log(e),np.log(e))/np.where(abs(D)<1e-9,1,D))
    G=rho*L
    worst[0]=max(worst[0],-np.linalg.eigvalsh(G)[0]); worst[1]=max(worst[1],abs(np.diag(G).real-q).max())
    worst[2]=max(worst[2],max(q1@e,q2@e)-1); worst[3]=max(worst[3],abs(np.trace(rho/e[:,None]).real-1))
    g=(p*np.log(e)).sum()
    for _ in range(60):   # certified legal: sup Tr(sigma E) <= max_q sum sqrt(q_i q_j)|E_ij|, exact for d=2
        H=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)); H=(H+H.conj().T)*rng.choice([1e-3,1e-2,.1,.5])
        w,V=np.linalg.eigh(np.diag(np.log(e))+H); E=(V*np.exp(w))@V.conj().T; f=lambda x:-(np.sqrt((1-x)*q1+x*q2)@A@np.sqrt((1-x)*q1+x*q2)); A=abs(E); x=np.linspace(0,1,41); E=E/(max(-f(y) for y in x))
        w,V=np.linalg.eigh(E); best=max(best,np.trace(rho@((V*np.log(w))@V.conj().T)).real-g)
print('min eig viol, diag err, legality excess, Tr rho E^-1 err',worst); print('best competitor minus g (must be <=0):',best, round(time.time()-t,1),'s')
