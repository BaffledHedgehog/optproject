"""Interval certificate of two analytic frozen returns over 0 <= z <= 9/100.

Python 3 standard library. The predictor and preconditioner are proposals
only. All bounds use integer arithmetic on intervals with grid 2**-80.
"""
from fractions import Fraction as Q
from itertools import combinations

UNIT = 1 << 80


def down(x):
    v = Q(x)*UNIT
    return v.numerator//v.denominator


class I:
    __slots__ = ("l", "h")

    def __init__(self,l,h):
        self.l, self.h = l,h
        assert type(l) is int and type(h) is int and l<=h

    def __neg__(self):
        return I(-self.h,-self.l)

    def __add__(self,v):
        v=box(v)
        return I(self.l+v.l,self.h+v.h)
    __radd__=__add__

    def __sub__(self,v):
        v=box(v)
        return I(self.l-v.h,self.h-v.l)

    def __rsub__(self,v):
        return (-self)+v

    def __mul__(self,v):
        v=box(v)
        p=self.l*v.l, self.l*v.h,self.h*v.l,self.h*v.h
        return I(min(p)//UNIT,-((-max(p))//UNIT))
    __rmul__=__mul__

    def __truediv__(self,v):
        v=box(v)
        assert v.l>0
        return self*I(UNIT**2//v.h, -((-UNIT**2)//v.l))

    def __rtruediv__(self,v):
        return box(v)/self

    def upper(self):
        return max(abs(self.l),abs(self.h))

    def lower(self):
        return max(self.l,-self.h,0)

    def __repr__(self):
        return '[%.10g,%.10g]'%(self.l/UNIT,self.h/UNIT)


def box(x):
    if isinstance(x,I): return x
    if isinstance(x,int): return I(x*UNIT,x*UNIT)
    return I(down(x),-down(-Q(x)))


def hull(x,y):
    a,b=box(x),box(y)
    return I(min(a.l,b.l),max(a.h,b.h))


class D:
    """Forward derivatives. For n=1 also the second derivative."""
    __slots__=("x","p","s")
    def __init__(self,x,p,s=0):
        self.x, self.p, self.s=x,p,s

    def __neg__(self):
        return D(-self.x,[-a for a in self.p],-self.s)

    def __add__(self,v):
        if isinstance(v,D):
            return D(self.x+v.x,[a+b for a,b in zip(self.p,v.p)],self.s+v.s)
        return D(self.x+v,self.p,self.s)
    __radd__=__add__

    def __sub__(self,v):
        return self+(-v)

    def __rsub__(self,v):
        return (-self)+v

    def __mul__(self,v):
        if isinstance(v,D):
            s=(self.s*v.x + (self.p[0]*v.p[0])*2 + self.x*v.s) if len(self.p)==1 else 0
            return D(self.x*v.x,[a*v.x+self.x*b for a,b in zip(self.p,v.p)],s)
        return D(self.x*v,[a*v for a in self.p],self.s*v if len(self.p)==1 else 0)
    __rmul__=__mul__

    def __truediv__(self,v):
        if isinstance(v,D):
            x=self.x/v.x
            p=[(a-x*b)/v.x for a,b in zip(self.p,v.p)]
            s=(self.s-x*v.s-(p[0]*v.p[0])*2)/v.x if len(p)==1 else 0
            return D(x,p,s)
        return D(self.x/v,[a/v for a in self.p],self.s/v if len(self.p)==1 else 0)


PI=Q(14,500),Q(15,500),Q(471,500)
V=tuple((int(i==0)-PI[0],int(i==1)-PI[1]) for i in range(3))
LEN2=tuple(a*a+b*b+(a+b)**2 for a,b in V)
WORDS="012101001","102100110"
START=tuple(map(Q,(
    '0.575989043770546414679822','0.276285167326346303743352',
    '0.571349100376427222642927','0.274352231692683970653846')))


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def frozen(t,u):
    """Residuals in U=(y-y*)/(1+pi[2]*r), with u=4*z*z/3.

    Step 2 in A is 160*c in these coordinates. For the other word
    use U_2^A - U_2^B = (v_1^T h_0) (h_0-h_1)/(L_0 L_1).
    """
    conv=box if isinstance(t[0].x,I) else float
    a,b,d,c=t
    v=tuple((conv(x),conv(y)) for x,y in V)
    h=[(a*x+b*y,b*x+d*y) for x,y in v]
    L=[u+conv(w) for w in LEN2]
    shift=dot(h[0],v[1])*dot([x-y for x,y in zip(h[0],h[1])],v[2])/L[0]/L[1]/L[2]
    fs,states=[],[]
    for w in WORDS:
        y=(a*0,a*0)
        for j,k in enumerate(w):
            i=int(k)
            if j or w==WORDS[0]:
                states.append(y)
            if i==2:
                if w==WORDS[0]:
                    step=c*160
                    kappa=step*L[2]+dot(y,v[2])
                else:
                    step=c*160+shift
            else:
                step=(1-dot(y,v[i]))/L[i]
            y=tuple(r+step*s for r,s in zip(y,h[i]))
        fs.extend(y)
    return fs,states,kappa


def jac(t,u):
    x=[D(v,[int(i==j) for j in range(4)]) for i,v in enumerate(t)]
    fs,states,kappa=frozen(x,u)
    return [f.x for f in fs],[f.p for f in fs],[(a.x,b.x) for a,b in states],kappa.x


def inverse(M):
    rows=[row+[int(i==j) for j in range(4)] for i,row in enumerate(M)]
    for i in range(4):
        k=max(range(i,4),key=lambda j:abs(rows[j][i]))
        rows[i],rows[k]=rows[k],rows[i]
        p=rows[i][i]
        rows[i]=[x/p for x in rows[i]]
        for j in range(4):
            if j!=i:
                rows[j]=[x-rows[j][i]*y for x,y in zip(rows[j],rows[i])]
    return [row[4:] for row in rows]


def predictor(t,u):
    for k in range(4):
        f,m,_,_=jac(t,float(u))
        t=[x-dot(row,f) for x,row in zip(t,inverse(m))]
    return t


def residual(t,u):
    f,_,_=frozen([D(box(x),[]) for x in t],box(u))
    return [v.x for v in f]


def initial():
    """Image of the original 10**-16 box under the change of variables."""
    a,b,d,r=[hull(x-Q('1e-16'),x+Q('1e-16')) for x in START]
    kappa=(1-r*(PI[0]+PI[1]))/(1+r*PI[2])
    y=box(0),box(0)
    for i in [0,1]:
        x0,x1=V[i]
        h=a*x0+b*x1,b*x0+d*x1
        step=(1-dot(y,V[i]))/LEN2[i]
        y=tuple(r0+step*s for r0,s in zip(y,h))
    return a,b,d,(kappa-dot(y,V[2]))/LEN2[2]/160


def check():
    if not __debug__:
        raise RuntimeError('Run without -O so that inequalities are checked.')
    assert sum(PI)==1 and min(PI)>0
    assert all(w.count('2')==1 and w[2]=='2' for w in WORDS)
    assert WORDS[0][:2]=='01' and WORDS[1][:2]=='10'
    n,rad=1024,Q('1e-7')
    radius=hull(-rad,rad)
    u0=Q(0)
    t0=predictor([float(x) for x in START[:3]]+[1.],u0)
    original=initial()
    initial_error=max((v-x).upper() for v,x in zip(original,t0))
    assert initial_error<UNIT*Q('1e-12')
    f0=residual(t0,u0)
    lip=res=delta=0
    sep=kap=UNIT
    for j in range(1,n+1):
        u1=Q(27*j,2500*n)
        # Exact rationals represented by the candidate binary floats
        # are the nodes of the predictor. Only proposals use floats.
        t1=predictor(t0,u1)
        u=hull(u0,u1)
        t=[hull(x,y) for x,y in zip(t0,t1)]
        midpoint=[(x+y)/2 for x,y in zip(t0,t1)]
        B=[[box(x) for x in row] for row in inverse(jac(midpoint,float((u0+u1)/2))[1])]

        # Enclose the Jacobian on the entire moving box. No separate
        # nonsingularity check for B is needed once ||I-B F'|| < 1.
        _,m,states,kappa=jac([x+radius for x in t],u)
        lip=max([lip]+[sum((int(i==k)-dot(row,col)).upper()
                           for k,col in enumerate(zip(*m))) for i,row in enumerate(B)])

        # One-dimensional derivative along the predictor, 0<=lambda<=1.
        # Linear interpolation of a function has error at most sup|f''|/8.
        line=[D(x,[box(b)-box(a)]) for x,a,b in zip(t,t0,t1)]
        fss=[v.s for v in frozen(line,D(u,[box(u1-u0)]))[0]]
        f1=residual(t1,u1)
        res=max([res]+[max(dot(row,f0).upper(),dot(row,f1).upper())+
                        (dot(row,fss).upper()+7)//8 for row in B])

        assert len(states)==17
        sep=min(sep,min(max((a-c).lower(),(b-d).lower())
                        for (a,b),(c,d) in combinations(states,2)))
        kap=min(kap,kappa.l)
        e=[(x+radius-a).upper() for x,a in zip(t[:3],original[:3])]
        delta=max(delta,max(e[0],e[2])+e[1])
        u0,t0,f0=u1,t1,f1

    assert u0==Q(4,3)*Q('0.09')**2
    assert lip<UNIT*Q('0.72') and res<UNIT*Q('1e-8')
    assert res+lip*rad<UNIT*rad
    assert sep>UNIT*Q('0.016') and kap>UNIT*Q('0.78')
    assert delta<UNIT*Q('0.007')
    print(n, 'equal cells for 4z^2/3 over [0,27/2500], radius 1e-7')
    for name,value,sense,nplaces in [
        ('initial discrepancy',initial_error,'<=',16),
        ('max ||I-B dF||_inf',lip,'<=',7),
        ('max ||B F(predictor)||_inf',res,'<=',13),
        ('min normalized separation',sep,'>=',7),
        ('min kappa',kap,'>=',7),
        ('max ||K-K(0)||_inf',delta,'<=',8)]:
        sign=1 if sense=='>=' else -1
        power=10**nplaces
        val=sign*((value*sign*power)//UNIT)
        print(name,sense,str(val//power)+'.'+str(val%power).zfill(nplaces))
    print('OK. Contraction, inclusion, separation and variation certified.')


if __name__=='__main__':
    check()
