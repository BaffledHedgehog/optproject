"""Numerical check of two prescribed cycles on probability simplexes."""
from decimal import Decimal as D, localcontext
from math import lcm
from argparse import ArgumentParser


def dot(x, y):
    return sum(a*b for a,b in zip(x,y))


def example(a,b,total,by_gap,steps,eta):
    m=a+b
    word=[i for k in range(lcm(a,b)) for i in (k%a,a+k%b)]
    p=[total/a]*a+[(1-total)/b]*b
    S=dot(p,p)
    M=D(1).exp()*D('1.01')
    B=[1+S-2*t for t in p]
    r=[1/v if by_gap else D(1) for v in B]
    Z=sum(t/q for t,q in zip(p,r))
    K=(M-D('0.5'))*sum(t*q*h for t,q,h in zip(p,r,B))
    s=[-M*B[i]*r[i]+sum(r[j]*(p[i]+p[j]-S) for j in word[:word.index(i)]) for i in range(m)]
    # On the active face, u has zero sum and <u,e_i-p> = 1+s_i/K.
    u=[(t-sum(s)/m)/K for t in s]
    y=eta
    t=[eta*(z-D(1)/m) for z in u]  # x-p in the first m coordinates
    assert min(ti+pi for ti,pi in zip(t,p))>0 and abs(sum(t)+y)<D('1e-30')
    print(f'Delta_{m+1}, period {len(word)}, expected kh={K*Z:.11f}, kG={[float(M*Z*r[i]*B[i]) for i in (0,a)]}, kalpha={[float(Z*r[i]) for i in (0,a)]}')
    print(f'initial last coordinate {eta}, first coordinates:',*[f'{ti+pi:.12f}' for ti,pi in zip(t,p)])
    assert steps >= len(word)
    maxg=maxa=slope=D(0)
    for k in range(steps):
        i=word[k%len(word)]
        assert all(t[i] < z for j,z in enumerate(t) if i!=j) and t[i]<1+y and y>0, (a,b,k,i,y)
        n2=dot(t,t)
        h=y+(n2+y*y)/2
        g=dot(t,p)+n2+y*(y+1)-t[i]
        Mk=D(1).exp()*(D(1)+(n2+(1+y)**2).sqrt()/100)
        d=[D(i==j)-p[j]-t[j] for j in range(m)]
        alpha=g/(Mk*(dot(d,d)+y*y))
        assert 0<alpha<1
        if k>=steps-len(word):
            slope+=alpha/((1-alpha)*y)
            maxg=max(maxg,abs(k*g-M*Z*r[i]*B[i]))
            maxa=max(maxa,abs(k*alpha-Z*r[i]))
        t=[z+alpha*w for z,w in zip(t,d)]
        y*=1-alpha
    print(f'{steps} choices agree, last kh={k*h:.9f}, max errors last period: kG {maxg:.8f}, k alpha {maxa:.8f}')


    direct=D(len(word))/slope
    print(f'last period: reciprocal mean increment of 1/z = {direct:.10f}, error {abs(direct-K*Z):.9f}')


def run(steps=10000,eta='0.0001'):
    with localcontext() as ctx:
        ctx.prec=42
        P=D('0.608')
        for _ in range(8):
            P-=(10*P**3-15*P**2+12*P-4)/(30*P**2-30*P+12)
        for args in [(5,6,D('0.5'),False),(2,3,P,True)]:
            example(*args,steps,D(eta))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--steps',type=int,default=10_000)
    parser.add_argument('--eta',default='0.0001')
    args=parser.parse_args()
    run(args.steps,args.eta)
