"""Independent 60-decimal check. Usage: python high_precision.py [edge relu ...]."""
import csv
import sys
from pathlib import Path
from mpmath import mp, mpf as R

mp.dps = 60
tiny = R("1e-49")
def dot(a, b): return mp.fdot(a, b)
def sq(a): return dot(a, a)
def diff(a, b): return [u-v for u,v in zip(a,b)]
def vec(*a): return list(map(R, a))
def scale(a, k): return [v*k for v in a]

def problem(name):
    x = scale(vec(2,3,5), R(1)/10)
    L0 = L1 = gamma = 1
    if name == 'relu':
        # Gaussian ReLU kernel expressed via the Gram determinant.
        t = scale(vec(11,11,0), R(1)/20)
        def evaluate(z):
            u,v,w = sq(z),sq(t),dot(z,t)
            D = mp.sqrt(max(0,u*v-w*w))
            P = mp.pi-mp.atan2(D,w)
            f = (u+v)/4 - (D+P*w)/(2*mp.pi)
            g = [(a - (D*a/u+P*b)/mp.pi)/2 for a,b in zip(z,t)]
            return f-R(1)/800,g
        return x,evaluate,R('.5'),1,1,[2]
    if name.startswith('cycle'):
        p = scale(vec(1,6,12), R(1)/19)
        v = (scale(vec(-2,-1,3), R(1)/40) if name=='cycle1'
             else scale(vec(-1,1,0), R(1)/15))
        x = [a+(b-R(1)/3)/10000 for a,b in zip(p,v)]+[R('.0001')]
        c,dist,off,L0 = p+[-1],1,[3],3/mp.e-1
    elif name in ('exp','concave'):
        x = scale(vec(4,5,6,5,80), R('.01'))
        c,dist,off,L0 = scale(vec(1,2,3,4,-10),R('.1')),1,[4],R('.1')
        L1 = 1+2*mp.sqrt(5) if name=='exp' else 4/mp.sqrt(5)
        if name=='concave': gamma = 2/(mp.e**2-1)
    else:
        c,dist,off = {'edge':(vec(1,1,0),R('.5'),[2]),
                      'vertex':(vec(2,0,0),1,[1,2]),
                      'center':(vec(0,0,0),R(1)/3,[])}[name]
    def evaluate(z):
        d = diff(z,c)
        q = (sq(d)-dist)/2
        if name in ('exp','concave'):
            b = 2 if name=='exp' else -1
            return (mp.exp(b*q)-1)/b,scale(d,mp.exp(b*q))
        return q,d
    return x,evaluate,L0,L1,gamma,off

def check(name,rule,rows):
    x,fun,L0,L1,gamma,off = problem(name)
    I = range(len(x))
    initial,history,r,width = x,[],R(1),1
    before = lower_err = bound = mp.inf
    nh,nu,ng = {},{},{}
    face = None
    attempts = accepted = error = 0
    for k in range(300001):
        h,g = fun(x)
        assert abs(sum(x)-1)<tiny and min(x)>=-tiny and -tiny<=h<=bound+tiny
        i = min(I,key=g.__getitem__)
        G = dot(g,x)-g[i]
        lower_err = min(lower_err,G/gamma-h)
        assert lower_err>=-tiny
        if face is None and all(abs(x[z])<tiny for z in off): face=k
        for eps in rows:
            if eps not in nh and h<=eps: nh[eps]=k
            if eps not in nu and h+lower_err<=eps: nu[eps]=k
            if eps not in ng and G/gamma<=eps:
                ng[eps]=(k,attempts,accepted,face,k+1)
                if eps==R('1e-4'):
                    print(name,rule,'at 1e-4, k =',k, 'G/gamma pre-min -> hit',
                          mp.nstr(before,13),mp.nstr(G/gamma,13),flush=True)
        if len(ng)==len(rows) or k==300000:
            break
        before = min(before,G/gamma)
        M = mp.e*(L0+L1*mp.sqrt(sq(g)))
        d,limit = [int(j==i)-x[j] for j in I],R(1)
        if rule=='AWAY':
            m = max((j for j in I if x[j]>tiny),key=g.__getitem__)
            if g[m]-dot(g,x)>G and x[m]<1:
                d,limit = [x[j]-int(j==m) for j in I], x[m]/(1-x[m])
        a = min(limit,-dot(g,d)/(M*sq(d)))
        y = [x[j]+a*d[j] for j in I]
        def model(z):
            v = diff(z,x)
            return dot(g,v)+M*sq(v)/2
        if rule in ('BLOCK','MASS'):
            r *= 1-a
            history.append((i,a))
            if (len(history)==width if rule=='BLOCK' else 2*r<=1):
                attempts += 1
                direct = scale(diff(y,scale(initial,r)),1/(1-r))
                weights,p = [R(0) for _ in I],R(1)
                for j,u in reversed(history):
                    weights[j] += u*p
                    p *= 1-u
                weighted = scale(weights,1/sum(weights))
                error = max(error,*map(abs,diff(direct,weighted)))
                assert error<tiny and abs(sum(weights)+r-1)<tiny
                if L1*mp.sqrt(sq(diff(direct,x)))<=1 and model(direct)<=model(y):
                    y = direct
                    accepted += 1
                initial,history,r,width = y,[],R(1),2*width
        bound = h + model(y)
        x = y
    for eps,values in rows.items():
        kg,tr,ac,fc,calls=ng.get(eps,(None,)*5)
        got=(nh.get(eps),kg,nu.get(eps),tr,ac,fc,calls)
        assert got==values, (name,rule,eps,got,values)
    print("verified",name,rule,"N_G",*[ng.get(e,(None,))[0] for e in rows],
          "max |direct-weighted|",mp.nstr(error,4),flush=True)

if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Run without -O.")
    data = Path(__file__).resolve().parents[1]/'data/blocks.csv'
    cases = set(sys.argv[1:])
    groups = {}
    with data.open() as f:
        for name,rule,eps,*values in list(csv.reader(f))[1:]:
            if cases and name not in cases: continue
            groups.setdefault((name,rule),{})[R(eps)] = tuple(int(v) if v else None for v in values)
    assert groups
    for (name,rule),rows in groups.items():
        check(name,rule,rows)
    print('Matched',sum(map(len,groups.values())),'sets of counters.')
