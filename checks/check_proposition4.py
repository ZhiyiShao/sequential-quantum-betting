"""Proposition 4 (two half-space constraints that do not meet in the Bloch ball): compares the claimed growth rate with a numerical
optimum over a sampled null set, and simulates the axis-switching strategy, whose regret should grow like log n."""
import numpy as np, time
from scipy.optimize import minimize
rng=np.random.default_rng(3); c=.5; th=np.deg2rad(150); n1=np.array([0,0,1.]); n2=np.array([np.sin(th),0,np.cos(th)])
print('1+n1n2 < 2c^2:',1+n1@n2,2*c*c)
h=lambda p,q:p*np.log(p/q)+(1-p)*np.log((1-p)/(1-q))
# sup over S of Tr sigma E for E=e0(I+b.sigma): e0(1+max b.r); max over S by fine sampling of S (outer check through random search + polishing)
V=rng.normal(size=(400000,3)); V/=np.linalg.norm(V,axis=1)[:,None]; V[:200000]*=rng.random(200000)[:,None]**(1/3)
SS=V[(V@n1<=c)&(V@n2<=c)]
# add boundary discs
def disc(n,o,k=4000):
    e1=np.cross(n,[0.3,.9,.2]);e1/=np.linalg.norm(e1);e2=np.cross(n,e1);a=rng.random(k)*2*np.pi;R=np.sqrt(1-c*c)
    P=c*n+R*(np.cos(a)[:,None]*e1+np.sin(a)[:,None]*e2); assert (P@o<c).all(); return P
SS=np.vstack([SS,disc(n1,n2),disc(n2,n1)])
def val(b,r):
    B=np.linalg.norm(b); e0=1/(1+(SS@b).max()); return np.log(e0)+.5*np.log(1-B*B)+(np.arctanh(B)/B if B>1e-9 else 1)*(r@b)
bad=-9
for _ in range(12):
    while True:
        r=rng.normal(size=3); r*=rng.random()**(1/3)*.95/np.linalg.norm(r)
        if max(r@n1,r@n2)>c+.02: break
    m=max(r@n1,r@n2); g=h((1+m)/2,(1+c)/2)
    f=lambda x:-val(x*np.tanh(np.linalg.norm(x))/max(np.linalg.norm(x),1e-9)*.9999,r)
    b=max(-minimize(f,x0,method='Nelder-Mead',options=dict(maxiter=350)).fun for x0 in (r,rng.normal(size=3)*.3)); bad=max(bad,b-g); 
print('best numerical growth minus formula (sampled S, so tiny positive allowed):',bad)
# strategy
def run(r,n,C=12.,cap=.95):
    m=[r@n1,r@n2]; g=h((1+max(m))/2,(1+c)/2) if max(m)>c else 0.; s=[0,0];N=[0,0];es=[0,0];eN=[0,0];k=0;R=0;out={}
    u=rng.random(n); marks={10**j for j in range(2,7)}
    for t in range(1,n+1):
        if k<C*(1+np.log(t)): i=k%2;k+=1; x=1 if u[t-1]<(1+m[i])/2 else -1; es[i]+=x;eN[i]+=1;s[i]+=x;N[i]+=1;R+=g
        else:
            i=0 if es[0]/eN[0]>=es[1]/eN[1] else 1; q=min(s[i]/N[i],cap); p=(1+m[i])/2
            R+=g-(p*np.log((1+q)/(1+c))+(1-p)*np.log((1-q)/(1-c)) if q>c else 0.)
            x=1 if u[t-1]<p else -1; s[i]+=x;N[i]+=1
        if t in marks: out[t]=R
    return out
t0=time.time()
for r in ([.1,.2,.7],[.6,0,-.6],[0,.1,.52],[.0,.1,.1]):
    r=np.array(r); o=[run(r,100000) for _ in range(12)]; print(r,'m',np.round([r@n1,r@n2],3),{t:round(np.mean([x[t] for x in o]),2) for t in o[0]})
print(round(time.time()-t0,1),'s')
