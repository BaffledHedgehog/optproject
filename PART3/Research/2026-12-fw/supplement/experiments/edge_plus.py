"""Reproduce the flat-face supplement. Python >= 3.10, standard library.
Default: full binary64 runs. --quick stops the four main runs at 1e-4.
The rational identities are exact. Finite trajectories illustrate the limits.
"""
import argparse
from fractions import Fraction as F
import math

def check(ok, text):
    if not ok:
        raise AssertionError(text)

def rational():
    count = 0
    for eta in [F(1,3), F(2,9), F(1,8)]:
        rho = 1-eta
        for d in range(2,16):
            for l in range(1,d):
                if math.gcd(l,d)!=1:
                    continue
                p = F(l,d)
                word = [int((i+1)*p)-int(i*p) for i in range(d)]
                U = eta**2*(sum(rho**(r-1)*int((r+1)*p) for r in range(1,d+1))
                             + l*rho**d/eta)/(1-rho**d)
                L = U-eta**2*rho**(d-2)/(1-rho**d)
                past = [eta*sum(rho**(r-1)*word[(i-r)%d] for r in range(1,d+1))
                        /(1-rho**d) for i in range(d)]
                check(L == max(z for z,s in zip(past,word) if s), 'L')
                check(U == min(z for z,s in zip(past,word) if not s), 'U')
                energy = eta*sum(rho**(j-1)*min(p,1-p,abs(j*p-round(j*p)))
                                 for j in range(1,d+1))/(1-rho**d)
                for theta in (L,(L+U)/2,U):
                    u,v = theta,1-theta
                    beta = 1/u+1/v
                    q = [beta*(theta-z) for z in past]
                    D = [beta*(s-theta) for s in word]
                    check(all(q[(i+1)%d]==rho*q[i]-eta*D[i] for i in range(d)), 'map')
                    check(all(x*y>=0 for x,y in zip(q,D)), 'signs')
                    check(sum(y*y+x*y for x,y in zip(q,D))/d==beta**2*energy,'C')
                    check(min(x/y for x,y in zip(q,D))==
                          beta*min(u*(theta-L),v*(U-theta)), 'R')
                    count += 1
    print('Exact rational checks:',count,flush=True)

def radial(b,x0,y0,goals):
    # b=1 is the square. For b>1 use the disk with x1>=b.
    v = math.sqrt(1-(2-b)**2) if b>1 else 1.
    A = .5/math.sqrt(b)
    c = A/b
    M = math.e*(.5+1.5*A)
    kappa = c/(2*(2*M-c))-v*v/(2*b*b)-math.e*.5*v*v/math.sqrt(b)
    z,y = x0-b,y0
    check(z>=0 and (x0-2)**2+y*y<=1, 'feasibility')
    first = {}
    predicted = []
    intercept = linear = None
    for k in range(5_000_001):
        x1 = b+z
        t = math.sqrt(x1*x1+y*y)
        gn = .5/math.sqrt(t)
        if b>1 and 2-x1/t>b:
            sz,sy=2-b-x1/t,-y/t
        else:
            sz,sy=0., -v if y>=0 else v
        G = (gn/t)*(x1*(z-sz)+y*(y-sy))
        if k==1000:
            intercept = M*v*v/G-k-kappa*math.log(k)
            for exponent in goals:
                T = M*v*v*10**exponent/.75
                predicted.append(math.ceil(T-kappa*math.log(T)-intercept))
            linear = math.ceil(M*v*v*1e4/.75+k-M*v*v/G)
        while len(first)<len(goals) and G*10**goals[len(first)]<=.75:
            first[goals[len(first)]]=k
        if len(first)==len(goals):
            return list(first.values()), predicted, kappa, intercept, linear
        alpha = min(1., G/(math.e*(.5+1.5*gn)*((z-sz)**2+(y-sy)**2)))
        z += alpha*(sz-z)
        y += alpha*(sy-y)
    raise RuntimeError('budget exhausted')

def mixed(steps):
    for m,cubic in [(1.,0.),(-1.,0.),(.01,0.),(0.,.25)]:
        # u=y+m*z, f=z+u²/2+cubic*u³/6 on [0,1] x [-1,1].
        M = 3*math.e
        kappa = 1/(2*(2*M-1))
        expected = m*(12*math.e-7/3)
        z,y = .05,0.
        inc = 0
        K = {}
        for k in range(steps+1):
            u=y+m*z
            gy=u+cubic*u*u/2
            gz=1+m*gy
            sign=1 if gy>=0 else -1
            dy=y+sign
            G=gz*z+gy*dy
            check(gz>0 and z>0,'left face')
            if k>steps-100:
                inc += G>last
            if k>=steps-1:
                W=M/G
                K[sign]=W-kappa*math.log(W)-k
            if k==steps:
                break
            alpha=min(1.,G/(math.e*(2+math.hypot(gz,gy))*(z*z+dy*dy)))
            z*=1-alpha
            y-=alpha*dy
            last=G
        diff=K[1]-K[-1]
        print(f'm={m:g} cubic={cubic:g} n={steps} K+ minus K- {diff:.8f} '
              f'theory={expected:.8f} rises={inc}/100',flush=True)
        check(abs(diff-expected)<.02 and inc==(50 if abs(expected)>1 else 0),'phases')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick',action='store_true')
    quick=parser.parse_args().quick
    rational()
    chord=radial(1.25,1.25,.25,[4,6,8])[0]
    print('On the chord, exponents 4,6,8:',chord,flush=True)
    check(chord==[57,95,134], 'chord')
    goals=[4] if quick else [4,5,6]
    for b,x,y,truth in [
        (1.25,2.,.4,[18572,185661,1856538]),
        (1.25,2.6,-.25,[18579,185668,1856545]),
        (1.,2.,.4,[45319,453065,4530492]),
        (1.,2.6,-.25,[45326,453073,4530500])]:
        hit,pred,kap,K,_=radial(b,x,y,goals)
        print(f'b={b:g} x0=({x:g},{y:g}) kappa={kap:.10f} K(1000)={K:.6f} '
              f'forecast={pred} measured={hit}',flush=True)
        check(pred==hit==truth[:len(goals)], 'table')
    errors=[]
    for i in range(11,20):
        for x,y in [(2.,0.),(2.,.4),(2.,.8),(2.6,-.25),(2.6,.6),(2.9,.2)]:
            hit,pred,_,_,linear=radial(i/10,x,y,[4])
            if hit!=pred:
                print('Grid mismatch',i/10,x,y,pred,hit)
                check((i,x,y,pred,hit)==(14,2.,.8,[26306],[26307]),'grid case')
            errors.append((abs(hit[0]-pred[0]),abs(hit[0]-linear)))
    sums=[sum(col) for col in zip(*errors)]
    print('Grid size',len(errors),'absolute error totals, log and linear',sums,flush=True)
    check(sums==[1,157], 'grid')
    mixed(200000 if quick else 800000)
    print('All checks passed.')

if __name__=='__main__':
    main()
