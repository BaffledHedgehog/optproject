"""Independent v21 checks. No optimum is passed to the solver."""
import math
import json
from pathlib import Path
import numpy as np

METHODS = ('gap_log','gap_rational','norm_log','global_L','armijo','backtracking')
EPS = 1e-4
CAP = 20000

def solve(f, grad, lmo, start, D, L0, L1, K0, K1, L, method, eps=EPS):
    x = np.array(start,dtype=float); val = f(x); lower = -math.inf
    F = H = V = 1; g = grad(x); s = lmo(g); M=1.; initial=None
    for k in range(CAP+1):
        direction=s-x; r=float(np.linalg.norm(direction)); gap=float(-g@direction)
        assert gap >= -1e-10
        gap=max(0.,gap); lower=max(lower,val-gap); c=max(0.,val-lower)
        if initial is None: initial=c
        if c<=eps or k==CAP:
            return {'N':k,'F':F,'H':H,'V':V,'converged':bool(c<=eps),'certificate':float(c),'x':x.tolist()}
        assert r>0 and gap>0
        coeff=L0+L1*gap
        if method=='gap_log':
            alpha=min(1.,math.log1p(L1*D*gap/(coeff*r))/(L1*D*r)) if L1 else min(1.,gap/(L0*r*r)) if L0 else 1.
        elif method=='gap_rational':
            den=coeff*r*r+L1*D*r*gap
            alpha=min(1.,gap/den) if den else 1.
        elif method=='norm_log':
            coef=K0+K1*float(np.linalg.norm(g))
            alpha=min(1.,math.log1p(K1*gap/(coef*r))/(K1*r)) if K1 else min(1.,gap/(K0*r*r)) if K0 else 1.
        elif method=='global_L': alpha=min(1.,gap/(L*r*r)) if L else 1.
        else:
            alpha=1.
            if method=='backtracking': M*=.5
            for _ in range(100):
                if method=='backtracking': alpha=min(1.,gap/(M*r*r))
                trial=(1-alpha)*x+alpha*s; new=f(trial); F+=1
                target=val-alpha*gap/2 if method=='armijo' else val-alpha*gap+M*alpha**2*r*r/2
                if new<=target: break
                if method=='armijo': alpha*=.5
                else: M*=2
            else: raise AssertionError('line search failed')
        if method not in ('armijo','backtracking'):
            trial=(1-alpha)*x+alpha*s; new=f(trial); F+=1
        assert new<=val-alpha*gap/2+1e-10*max(1.,abs(val)), (method,new,val)
        if method=='gap_log':
            assert alpha+1e-12 >= min(1.,math.log(2)*gap/(D*D*coeff)) if coeff else alpha==1.
        if method=='gap_rational':
            assert alpha+1e-12 >= min(1.,gap/(D*D*(L0+2*L1*gap))) if coeff else alpha==1.
        x,val=trial,new; g=grad(x); H+=1; s=lmo(g); V+=1
        # Check the improved stopping bound for completed runs below.
    raise AssertionError('unreachable')

def poisson():
    rows=[]
    for n in (4,12):
      for seed in (11,29,47):
        rng=np.random.default_rng(seed); A=rng.normal(size=(12*n,n)); A/=np.linalg.norm(A,axis=1)[:,None]
        b=rng.normal(size=n); b*=1.2/np.linalg.norm(b); y=rng.poisson(np.exp(A@b)).astype(float)
        B=float(np.max(np.linalg.norm(A,axis=1))); L0=B**2*(1+float(np.mean(y*y))/2); L1=B**2
        def f(x): t=A@x; return float(np.mean(np.exp(t)-y*t))
        def grad(x): return A.T@(np.exp(A@x)-y)/len(y)
        for R in (.5,2.,4.):
          def lmo(g): r=np.linalg.norm(g); return -R*g/r if r else np.zeros_like(g)
          L=math.exp(B*R)*float(np.linalg.norm(A,2))**2/len(y)
          for name,sign in [('zero',0),('plus_axis',1),('minus_axis',-1)]:
            x=np.zeros(n); x[0]=sign*R
            initial=float(grad(x)@(x-lmo(grad(x))))
            for method in METHODS:
              res=solve(f,grad,lmo,x,2*R,L0,L1,L0,R*L1,L,method)
              if initial>EPS and method in ('gap_log','gap_rational','armijo'):
                a=2*L0*(2*R)**2/math.log(2) if method!='gap_rational' else 2*L0*(2*R)**2
                b=2*(1+L1*(2*R)**2/math.log(2)) if method!='gap_rational' else 2*(1+2*L1*(2*R)**2)
                if method=='armijo': a*=2; b*=2
                bound=math.ceil(a*(1/EPS-1/initial)+b*math.log(initial/EPS))
                assert res['N']<=bound
              rows.append(dict(n=n,seed=seed,R=R,start=name,method=method,**res))
    return rows

def triangle():
    vertices=np.array([[0.,0.],[1.,1.],[.05,-1.]])
    D=max(float(np.linalg.norm(a-b)) for a in vertices for b in vertices)
    def f(z): x,y=z; return x+x**3*(1+y*y/4)
    def grad(z): x,y=z; return np.array([1+3*x*x*(1+y*y/4),x**3*y/2])
    def hess(z): x,y=z; return np.array([[6*x*(1+y*y/4),1.5*x*x*y],[1.5*x*x*y,.5*x**3]])
    def lmo(g): return vertices[np.argmin(vertices@g)].copy()
    assert np.array_equal(lmo(grad(vertices[1])),vertices[2])
    rng=np.random.default_rng(123)
    for z in rng.dirichlet(np.ones(3),size=10000)@vertices:
        eig=np.linalg.eigvalsh(hess(z)); G=float(grad(z)@(z-lmo(grad(z))))
        assert eig[0]>=-1e-12 and eig[-1]<=8*G+1e-12 and G>=z[0]-1e-12
    # Since G<=D||grad||, K0=0,K1=8D are valid. L=8 by the trace bound.
    rows=[]
    for eps in (1e-4,1e-8,1e-12):
      for method in METHODS:
        res=solve(f,grad,lmo,vertices[1],D,0.,8.,0.,8*D,8.,method,eps)
        rows.append(dict(eps=eps,method=method,**res))
    return rows

def separation():
    rows=[]
    for R in (2.,4.,6.,8.,10.):
        A=math.exp(R); D=math.sqrt(R*R+5)
        def f(x): u,v,z=x; return math.exp(u)+A*v+z*z/2
        def grad(x): u,v,z=x; return np.array([math.exp(u),A,z])
        def lmo(g): return np.array([0.,0.,-np.sign(g[2])])
        for method in METHODS:
            res=solve(f,grad,lmo,[R,0,1],D,1.,1.,0.,1.,A,method)
            rows.append(dict(R=R,method=method,**res))
    return rows

def main():
    p=poisson(); t=triangle(); sep=separation()
    print('Poisson: configuration medians (N,F,H,V), successes; R-specific median N')
    for m in METHODS:
        rr=[r for r in p if r['method']==m]
        print(m,[float(np.median([r[key] for r in rr])) for key in ('N','F','H','V')],sum(r['converged'] for r in rr),[float(np.median([r['N'] for r in rr if r['R']==R])) for R in (.5,2.,4.)])
    print('Triangle: eps,method,N,F,certificate,x')
    for r in t: print(r['eps'],r['method'],r['N'],r['F'],r['certificate'],r['x'])
    print('Separation: R, method, N, F, certificate, converged')
    for r in sep: print(r['R'],r['method'],r['N'],r['F'],r['certificate'],r['converged'])
    out=Path(__file__).with_name('checks_v21.json');out.write_text(json.dumps({'poisson':p,'triangle':t,'separation':sep},indent=2)+'\n')

if __name__=='__main__': main()
