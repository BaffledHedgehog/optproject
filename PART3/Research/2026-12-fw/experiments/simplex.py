"""Vanilla FW (5), verification of gap, relative affine geometry and support size.
Requires Python 3.10+ and matplotlib for figures. Everything else uses stdlib.
Outputs are relative to this file; does not read or change the original manuscript.
"""
from pathlib import Path
import math, csv, sys
from math import e, sqrt, fsum, hypot, expm1, exp, log, log1p
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
                     'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.edgecolor':'#9aaab0','axes.linewidth':.6,'text.color':'#122e3a',
                     'axes.labelcolor':'#122e3a','axes.titlecolor':'#122e3a'})
colors=['#116d70','#c24a27','#3c5aab','#946844']
def write(name,data):
    with open(OUT/(name+'.csv'),'w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f, fieldnames=data[0].keys());writer.writeheader();writer.writerows(data)
def phi(t):
    if t<1e-3: return .5+t*(1/6+t*(1/24+t*(1/120+t/720)))
    return (expm1(t)-t)/(t*t)
def indices(n):
    k=1;out={0,1,2,3,4,5,6,7,10,20,50,100,1000,10000,20000,n}
    while k<n:
        out.add(k);k=max(k+1,round(k*1.04))
    return out
def sim(n, m, start, name, limit, a=None, stop=False):
    # f(x)=0.5*||x-a||^2. The optimum is uniform over the first m coordinates.
    if a is None:
        a=[1.0]*m+[0.]*(n-m)
    t=a[0]-1/m
    assert min(a[:m])==max(a[:m]) and all(aj<t for aj in a[m:])
    x=list(start);assert abs(sum(x)-1)<1e-14 and min(x)>=0
    ref=[1/m]*m+[0.]*(n-m)
    B=C=U=math.inf
    track=indices(limit)
    trace=[]; hits={};lmin=math.inf;predicted=None; margins=None
    for k in range(limit+1):
        g=[xi-ai for xi,ai in zip(x,a)]
        j=g.index(min(g));gg=hypot(*g)
        r2=fsum((xi-(i==j))**2 for i,xi in enumerate(x))
        gap=fsum(xi*(gi-g[j]) for xi,gi in zip(x,g))
        # Stable loss difference, with a linear term from inactive coordinates
        h=fsum((xi-ri)**2/2 for xi,ri in zip(x,ref))+fsum(x[i]*(t-a[i]) for i in range(m,n))
        assert -1e-13<=h<=gap+1e-11
        if k==0:B=C=gap
        U=min(U,gap)
        lam=gap/(2*gg*r2) if gap*r2*gg>0 else None
        M=e*(1+gg);alpha=min(1.,gap/(M*r2)) if r2 else 0
        if lam is not None:lmin=min(lmin,lam)
        if m==1 and predicted is None and r2>0:
            mu=(sorted(g)[1]-g[j])/sqrt(2)-sqrt(r2)
            if mu>0:
                predicted=k+math.ceil(e*(1+hypot(*a)+1)*sqrt(r2)/mu)
                margins=(k,mu)
        for key,val in [('G',gap),('h',h),('U',U),('B',B),('C',C)]:
            if key not in hits and val<=1e-4:hits[key]=k
        if k in track or k in hits.values() or k==limit:
            trace.append(dict(run=name,k=k,h=h,gap=gap,lam=lam,step=alpha,B=B,C=C,U=U,
                              kG=k*gap,kh=k*h,k_lambda=k*lam if lam else None,
                              oracle=j+1,point=" ".join('%.16g'%xj for xj in x)))
        if gap==0 or (stop and gap<=1e-4):break
        assert alpha>0
        actual=alpha*gap-.5*alpha**2*r2
        w=1-phi(alpha*sqrt(r2))/e
        assert actual+1e-15>=w*alpha*gap and actual<=h+1e-12
        if k==limit:break
        B*=1-.5*alpha
        C*=1-w*alpha
        U=max(0.,U-actual)
        x=[(1-alpha)*xi+alpha*(i==j) for i,xi in enumerate(x)]
    assert predicted is None or k<=predicted
    if 1<m<n:
        b=1-1/m;grad=hypot(*(ri-ai for ri,ai in zip(ref,a)))
        Mstar=e*(1+grad)
        constants=(b*(Mstar-.5),b*Mstar,Mstar/(2*grad))
        if k>=50000:
            for got,want in zip((k*h,k*gap,k*lam),constants):
                assert abs(got/want-1)<.01,(name,got,want)
    else: constants=(None,)*3
    summary=dict(run=name,n=n,support=m,end=k,N_G=hits.get('G'),N_h=hits.get('h'),N_U=hits.get('U'),
                N_B=hits.get('B'),N_C=hits.get('C'),minimum_lambda=lmin,lim_kh=constants[0],
                lim_kG=constants[1],lim_klambda=constants[2],vertex_test=margins,vertex_bound=predicted)
    return trace,summary

def main():
    init=[.2,.3,.5];summaries=[];traces=[]
    fig,ax=plt.subplots(1,3,figsize=(10,3.0),layout='constrained')
    names=['Вершина','Ребро','Центр']
    for i,(m,a,K) in enumerate([(1,[2.,0,0],80),(2,[1.,1.,0.],100000),(3,[0.,0.,0.],220)]):
        T,H=sim(3,m,init,'triangle'+str(m),K,a)
        traces+=T;summaries.append(H)
        assert H['N_G']==[5,23137,95][i]
        for j,key in enumerate(['gap','lam']):
            x,y=zip(*[(r['k']+1,r[key]) for r in T if r[key] and r['k']<=H['N_G']])
            ax[j].loglog(x,y,color=colors[i],label=names[i],lw=1.6)
            ax[j].plot(x[-1],y[-1],marker='o',ms=3,color=colors[i])
        if i==1:
            for j,(key,label) in enumerate([('B',r'$B_k$'),('C',r'$C_k$'),('gap',r'$G_k$'),('h',r'$h_k$')]):
                ax[2].loglog([r['k']+1 for r in T],[r[key] for r in T],label=label,
                             color=colors[j],lw=1.6,ls=['-','--','-','--'][j])
    for i,label in enumerate(['Текущий зазор $G_k$','Коэффициент $\\lambda_k$','Оценки на ребре']):
        ax[i].set_title(label,fontsize=10,loc='left',weight='bold')
        ax[i].set_xlabel('$k+1$'); ax[i].grid(which='major',color='#d9e3e5',alpha=.8,linewidth=.55)
    ax[0].axhline(1e-4,color='#42535a',ls=':',lw=.8);ax[0].legend(frameon=False,fontsize=8)
    ax[2].legend(frameon=False,ncol=2,fontsize=8)
    fig.savefig(ROOT/'paper'/'simplex.pdf',metadata={'CreationDate':None,'ModDate':None})
    for n,m in [(4,3),(10,2),(10,5),(10,9),(30,10)]:
        start=[(i+1)*2/(n*(n+1)) for i in range(n)]
        T,H=sim(n,m,start,'uniform_%d_%d'%(n,m),100000)
        traces+=T;summaries.append(H)
    # Nonsymmetric optimal face. No assumption of equal coordinates here.
    t=.5; a=[1.2,.8,0.]; x=init[:]; M=e*(1+sqrt(.5));kh=[]
    for k in range(100001):
        g=[xi-ai for xi,ai in zip(x,a)];j=g.index(min(g))
        d=[(i==j)-x[i] for i in range(3)];r2=fsum(di*di for di in d)
        gap=fsum(xi*(gi-g[j]) for xi,gi in zip(x,g))
        h=.5*((x[0]-.7)**2+(x[1]-.3)**2+x[2]**2)+.5*x[2]
        alpha=min(1.,gap/(e*(1+hypot(*g))*r2))
        if k>=90000:kh.append([k*h,k*gap,k*gap/(2*hypot(*g)*r2)])
        x=[v+alpha*dv for v,dv in zip(x,d)]
    write('asymmetric',[dict(quantity=tag,minimum=min(v),maximum=max(v)) for tag,v in zip(['kh','kG','k_lambda'],zip(*kh))])
    write('simplex_summary',summaries);write('simplex_trace',traces)
    for r in summaries:print(r)
if __name__=='__main__':main()
