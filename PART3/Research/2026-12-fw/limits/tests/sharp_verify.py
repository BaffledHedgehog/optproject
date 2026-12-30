"""Numerical cross-check of the explicit family. The proof uses exact asymptotics."""
from mpmath import mp
mp.dps=280
e=mp.e
A=1/(2*e-1)
be=1-1/e
b=3*A/5
r=mp.sqrt(A*A+b*b)
E=(mp.mpf(1),mp.mpf(0))
def add(x,y): return (x[0]+y[0],x[1]+y[1])
def mul(x,a): return (x[0]*a,x[1]*a)
def sub(x,y): return add(x,mul(y,-1))
def dot(x,y): return x[0]*y[0]+x[1]*y[1]
def norm2(x): return dot(x,x)
def phi(x,v): return add(x,mul(v,(1-dot(x,v))/(e*norm2(v))))
def prep(x,y):
    d=sub(y,x)
    return mul(d,1/(e*norm2(d)+dot(x,d)))
def best(x,vert):
    cost=[dot(x,v) for v in vert]
    s=sorted(cost)
    return cost.index(s[0]), s[1]-s[0]
def check(m):
    delta=A/(m+1)
    p=2*m+4
    a=[A+delta*be**(2*j+1) for j in range(m+1)]
    P=[(A-delta*be**(2*j),b) for j in range(m+1)]
    T=[(-z,b) for z in a]
    vbar=(1-b/r, -A/r)
    tau=(a[-1]+a[-2])/2
    v=mul(vbar,tau/(tau*vbar[0]-b*vbar[1]))
    W=phi(T[-1],v)
    J=mul(P[0],-delta)
    w=prep(W,J)
    q=prep(J,P[0])
    vertices=[E,mul(E,-1),v,w,q]
    points=[]
    for j in range(m+1): points.extend((P[j],T[j]))
    points.extend((W,J))
    branch=[1,0]*m+[1,2,3,4]
    assert len(points)==len(branch)==p
    c=[]; D=[]; mu=mp.inf
    for i,(pt,idx) in enumerate(zip(points,branch)):
        win,gap=best(pt,vertices)
        if win!=idx: return 'non-ideal m=%s step=%s expect=%s actual=%s'%(m,i,idx,win)
        assert gap>0
        mu=min(gap,mu)
        vert=vertices[idx]
        assert mp.sqrt(norm2(sub(phi(pt,vert),points[(i+1)%p])))<mp.mpf('1e-230')
        c.append(1-dot(pt,vert)); D.append(e*norm2(vert))
    assert min(c)>1
    assert abs(sum((cj**2*(1-1/(2*e))-cj)/di for cj,di in zip(c,D)))<mp.mpf('1e-230')
    val=min(c)*sum(1/di for di in D)/sum(cj/di for cj,di in zip(c,D))
    target=1-1/(2*e)
    assert val>=target
    z=mu/(10**6*p)
    t=mul(P[0],z)
    trajectory_gap=mp.inf
    for step in range(5*p):
        vindex,gap=best(t,vertices)
        assert vindex==branch[step%p]
        trajectory_gap=min(trajectory_gap,gap/z)
        vert=vertices[vindex]
        d=sub(vert,t)
        G= -dot(d,t)+(1+z)*z
        h= z+(norm2(t)+z*z)/2
        M=e*(1+mp.sqrt(norm2(t)+(1+z)**2))/2
        al=G/(M*(norm2(d)+z*z))
        assert G>h and 0<al<1
        t=add(t,mul(d,al)); z=z*(1-al)
    assert trajectory_gap>mu/2
    return '%3d min margin=%14s cmin=%s ratio=%s excess=%s'%(m,mp.nstr(mu,7),mp.nstr(min(c),7),mp.nstr(val,14),mp.nstr(val-target,7))
for m in [1,2,3,4,5,8,12,16,24,32,64,128,256,512]:
    print(check(m),flush=True)
