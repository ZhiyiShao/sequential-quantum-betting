"""Proof of Corollary 11, identity Tr Y (L_+ - L_-) = 2 theta |X|^2 + O(theta^2) with X = i[Gamma, L(rho)], Y = i[Gamma, rho], L = log E*.
Test case: d = 3, null = convex hull of the real pure states (invariant under SO(3)); E* is found numerically by a barrier method."""
import numpy as np, time
from scipy.optimize import minimize
rng=np.random.default_rng(1); d=3; t0=time.time()
fl=lambda H,f:(lambda w,V:(V*f(w))@V.conj().T)(*np.linalg.eigh(H))
# Null: convex hull of {vv^T, v real unit}. Legal: max_v v^T Re(E) v <= 1  <=>  lambda_max(Re E) <= 1.
IU=np.triu_indices(d); IL=np.triu_indices(d,1)
def un(x): A=np.zeros((d,d)); A[IU]=x[:6]; A=A+A.T-np.diag(np.diag(A)); B=np.zeros((d,d)); B[IL]=x[6:]; return A+1j*(B-B.T)
def Estar(r):   # dual: g = min_{sigma in S} D_M; primal via KKT parametrisation E=exp(H)/lambda_max(Re exp H), smooth where the max is simple
    # by convexity use barrier: maximise Tr r log E + mu log det(I-Re E)
    def ob(x,mu):
        H=un(x); E=fl(H,np.exp); M=np.eye(d)-E.real; w=np.linalg.eigvalsh(M)
        return 1e6 if w[0]<=0 else -(np.trace(r@H).real+mu*np.log(w).sum())
    H0=fl(r,np.log); E0=fl(H0,np.exp); H0=H0-np.eye(d)*(np.log(np.linalg.eigvalsh(E0.real)[-1])+.3)
    x=np.concatenate([H0.real[IU],H0.imag[IL]])
    for mu in (1e-1,1e-2,1e-3,1e-4,1e-5): x=minimize(ob,x,args=(mu,),method='BFGS',options=dict(gtol=1e-9,maxiter=600)).x
    return un(x)
def rs():
    G=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)); r=G@G.conj().T; r/=np.trace(r).real; return .85*r+.15*np.eye(d)/d
for k in range(6):
    r=rs(); L=Estar(r); K=rng.normal(size=(d,d)); h=1j*(K-K.T); c=lambda A,B:1j*(A@B-B@A); Y,X=c(h,r),c(h,L)
    w,V=np.linalg.eigh(L); hid=max(abs((V.conj().T@X@V).diagonal()))
    n=np.linalg.norm(X)**2; out=[]
    for t in (2e-2,1e-2):
        t/=np.linalg.norm(X); out.append(np.trace(Y@(Estar(r+t*X)-Estar(r-t*X))).real/(2*t*n))
    print('invariance',f"{abs(np.trace(L@Y)):.1e}",'hidden',f"{hid:.1e}",'|X|',round(np.linalg.norm(X),2),'ratio (should be 1):',np.round(out,3))
print(round(time.time()-t0,1),'s')
