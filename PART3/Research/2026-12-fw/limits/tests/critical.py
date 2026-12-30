"""Numerical check of the critical case m=4R; Python 3, standard library.
Run python critical.py [--steps 10000]. The seed comes from iterating two
prescribed FW steps at a fixed height, then undoing the cyclic shifts.
The subsequent trajectory uses the full linear oracle on the simplex.
The last column checks the negative margin of the forced frozen cycle
for the control f(x)=z+||x-pi||^2/2. All real arithmetic uses Decimal.
The finite checks complement the proof.
"""
import argparse
from decimal import Decimal as D, getcontext

getcontext().prec = 60
E = D(1).exp()
Z0 = D('1e-3')
TINY = D('1e-43')


def dot(x,y):
    return sum(t*v for t,v in zip(x,y))


def run(m,L1,steps):
    a,b = (m-1)//2, (m+1)//2
    R = D(m)/4
    L0 = R/E-L1
    pi = [D(1)/(m-1)]*a + [D(1)/(m+1)]*b
    A = [v/4 if i<a else -v/4 for i,v in enumerate(pi)]
    eta = D('0.001')
    assert L0>1+dot(A,A)+D('.001')
    P = m*m-1
    S = D(m)/P
    K = (R-D('.5'))*(1-S)
    b2 = 1+S-2*pi[a]
    slope0 = R*S*K-(2*R-1)*(m-2)/P
    # At height zero, <A,U> = -1/(4PK) and <A,v_i> = S/4 in group 1.
    correction = E*L1*(4*K/(1000*P)-D(1)/(P*P)+b2*S/4)
    predicted = (slope0-correction)/(K*K)
    assert predicted>0

    def lift(u,z):
        return [p+z*(v-c-D(1)/m) for p,v,c in zip(pi,u,A)]+[z]

    def project(x):
        dx = [v-p for v,p in zip(x,pi)]
        mean = sum(dx)/m
        return [d-mean for d in dx],mean

    def update(x,forced=None):
        # Gradient of z + ||P_T(x-pi)+zA||^2/2 + ||(I-P_T)(x-pi)||^2 * eta/2.
        t,h = project(x)
        z = x[-1]
        y = [v+z*c for v,c in zip(t,A)]
        g = [v+eta*h for v in y]+[1+dot(A,y)+eta*z]
        if forced is None:
            i,j = sorted(range(m+1),key=g.__getitem__)[:2]
        else:
            i,j = forced,(a if forced==0 else 0)
        gap = dot(g,x)-g[i]
        dn2 = 1-2*x[i]+dot(x,x)
        alpha = min(D(1), gap/(E*(L0+L1*dot(g,g).sqrt())*dn2))
        assert 0<alpha<1
        out = [(1-alpha)*v for v in x]
        out[i] += alpha
        return out,i,j,g[j]-g[i]

    def freeze(z):
        u = [D(0)]*m
        for _ in range(5000):
            old = u
            for i in (0,a):
                out = update(lift(u,z),i)[0]
                t,_ = project(out)
                u = [v/out[-1]+c for v,c in zip(t,A)]
            u = u[1:a]+u[:1]+u[a+1:]+u[a:a+1]
            if max(abs(x-y) for x,y in zip(u,old))<TINY:
                break
        else:
            raise RuntimeError('Frozen cycle did not settle.')
        x = lift(u,z)
        out,i,j,margin = update(x)
        assert {i,j}=={0,a} and margin>0
        # The gradient margin is z E(z).
        return x,(margin if i==0 else -margin)/(z*z)

    x,coarse = freeze(Z0)
    _,middle = freeze(D('1e-6'))
    _,fine = freeze(D('1e-10'))
    assert abs(fine-predicted)<abs(middle-predicted)<abs(coarse-predicted)
    assert abs(fine/predicted-1)<D('1e-7')
    minimum = low = D('Infinity')
    high = D(0)
    for k in range(steps):
        z = x[-1]
        assert min(x)>0 and abs(sum(x)-1)<TINY
        x,i,j,margin = update(x)
        want = (k//2)%a if k%2==0 else a+(k//2)%b
        assert i==want and margin>0, (m,L1,k,i,want,margin)
        minimum = min(minimum,margin)
        if k%2==0:
            assert j==a+(k//2)%b
            value = margin/(z*z)
            low,high = min(low,value),max(high,value)
    mean_D = (1/x[-1]-1/Z0)/steps
    assert abs(mean_D*K-1)<D('0.01')
    # Remove the mixed term, restore unit normal curvature and force
    # the same two branches. Now the oracle must prefer group 2 first.
    A,eta = [D(0)]*m,D(1)
    _,negative = freeze(D('1e-10'))
    control = -(2*R-1)*(m-2)/(P*K*K) - 4*E*L1/(P*K)
    assert negative<0 and abs(negative/control-1)<D('1e-7')
    print(f'{m:2}  {L1:.3f} {2*a*b:3}   {predicted:.10f}   '
          f'{coarse:.10f} {middle:.10f} {fine:.10f}   '
          f'{minimum:.4e}   [{low:.8f}, {high:.8f}]   {mean_D*K:.8f}   {negative:.10f}')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=10000)
    steps = parser.parse_args().steps
    if steps<84:
        parser.error('Use at least 84 steps to check both complete periods.')
    print('strict choices per run =',steps,' initial height =',Z0,
          ' decimal precision =',getcontext().prec)
    print(" m    L1    T      E'(0)       E(z)/z at 1e-3, 1e-6, 1e-10         "
          "min margin    even margins / z^2        K mean_D    control at 1e-10")
    for dim in (11,13):
        for l1 in (D(0),D('.001')):
            run(dim,l1,steps)
