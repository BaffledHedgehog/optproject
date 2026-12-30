"""Section 3.1. Stable coordinates relative to the minimum. Python 3.10+."""
from math import hypot, sqrt, e, expm1
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
GAMMA=.75
STARTS=[(2,.4),(2.6,-.25)]
CHECKS=(1e-4,1e-6,1e-8)

def phi(t):
    return .5+t*(1/6+t*(1/24+t/120)) if t<1.e-4 else (expm1(t)-t)/(t*t)

def simulate(shape,start,rule,limit):
    b=1.25 if shape=='left' else 1.
    yy=float(shape=='shifted')
    v=sqrt(7)/4 if shape=='left' else 1.
    z,y=start[0]-b,start[1]-yy
    base=hypot(b,yy)
    hits={}
    pre={}
    hist=[]
    minimum=float('inf')
    for k in range(limit+1):
        X,Y=b+z,yy+y
        t=hypot(X,Y)
        A=1/(2*sqrt(t))
        H=A/t
        h=(z*(2*b+z)+y*(2*yy+y))/((t+base)*(sqrt(t)+sqrt(base)))
        if shape in ('disk','ellipse','right'):
            w=.5 if shape=='ellipse' else 1.
            u=hypot(X,w*Y)
            sx=(w*Y)**2/(u*(u+X))
            sy=-w*w*Y/u
            if shape=='right':
                assert b+sx<=2.7
        elif shape=='shifted':
            sx=sy=0.
        else:
            sx=0.
            sy=-v if y>=0 else v
            if shape=='left':
                assert 2-X/t < b
        dx,dy=sx-z,sy-y
        d2=dx*dx+dy*dy
        gap=-H*(X*dx+Y*dy)
        M=e*(.5+1.5*A)
        lam=gap/(2*A*d2) if d2 else float('nan')
        alpha=min(1.,gap/(M*d2)) if d2 else 0.
        if rule=='open': alpha=2/(k+2)
        if k==0: B=C=gap/GAMMA
        assert h<=gap/GAMMA+1e-13 and gap>=0
        if rule=='vs':
            assert h<=C+1.e-13 and C<=B+1.e-13
            if shape in ('disk','right') and gap>0: assert lam>=.25-1.e-10
            if shape=='shifted' and gap>0: assert lam>=1/(4*sqrt(2))-1.e-11
        for tol in CHECKS:
            if gap<=tol*GAMMA and tol not in hits:
                hits[tol]=[k,h,gap,lam,minimum,B if rule=='vs' else '',C if rule=='vs' else '']
            if rule=='vs' and gap*(1/GAMMA-alpha/2)<=tol and tol not in pre and tol not in hits:
                pre[tol]=k+1
        hist.append((k,h,gap/GAMMA,lam,alpha,B,C))
        if gap==0 or len(hits)==3:break
        minimum=min(minimum,lam)
        B*=1-GAMMA*alpha/2
        C*=1-GAMMA*alpha*(1-phi(1.5*alpha*sqrt(d2))/e)
        z,y=(1-alpha)*z+alpha*sx,(1-alpha)*y+alpha*sy
    return hits,pre,hist

def main():
    OUT.mkdir(exist_ok=True)
    lines={}
    with (OUT/'cuts.csv').open('w',newline='') as f,(OUT/'cuts_trace.csv').open('w',newline='') as g:
        tab=csv.writer(f)
        tr=csv.writer(g)
        tab.writerow(['set','start','rule','tol','N_G','h','G','lambda','min_lambda_before','B','C','N_pre','last_index'])
        tr.writerow(['set','start','rule','k','h','G_over_gamma','lambda','alpha','B','C'])
        for shape in ('disk','right','ellipse','square','left','shifted'):
            starts=STARTS if shape!='shifted' else [(x,y+2) for x,y in STARTS]
            if shape in ('left','square'):starts=starts+[(1.25 if shape=='left' else 1,.25)]
            for j,start in enumerate(starts,1):
                for rule in ('vs','open'):
                    hits,pre,hist=simulate(shape,start,rule,100000 if rule=='vs' else 20000)
                    for tol in CHECKS:
                        tab.writerow([shape,j,rule,tol,*hits.get(tol,['']*7),pre.get(tol,''),hist[-1][0]])
                    for h in hist:
                        if h[0]<150 or h[0]%100==0 or h[0]==hist[-1][0]:
                            tr.writerow([shape,j,rule,*(h if rule=='vs' else h[:-2]+('',''))])
                    if rule=='vs':
                        print(shape,j,[a[0] for a in hits.values()], 'before',pre)
                        if (shape,j) in [('disk',1),('left',1),('left',3)]:lines[shape,j]=hist
                    elif j<3:print('open',hits.get(1e-4,['--'])[0])
    fig,ax=plt.subplots(2,3,figsize=(10,4.4),sharex='col',gridspec_kw={'height_ratios':[2,1]})
    for i,(key,title,N) in enumerate([(('disk',1),'Диск и правый срез',17),(('left',1),'Левый срез, старт вне хорды',20000),(('left',3),'Старт на хорде',134)]):
        data=list(zip(*lines[key][1 if i==1 else 0:N+1]))
        for col,style,color,name in [(5,'--','#994412',r'$B_k$'),(6,'-.','#7049a4',r'$C_k$'),(2,'-','#05827a',r'$G_k/\gamma$'),(1,'-','#112d45',r'$h_k$')]:
            ax[0,i].semilogy(data[0],data[col],style,lw=1.65,color=color,label=name)
        ax[1,i].semilogy(data[0],data[3],lw=1.45,color='#0e6572')
        if i==1:ax[0,i].set_xscale('log')
        ax[0,i].set_title(title,fontsize=10.4,color='#143c50')
        ax[1,i].set_xlabel('$k$',labelpad=1)
        for a in ax[:,i]:
            a.spines[['top','right']].set_visible(False)
            a.tick_params(labelsize=8.5)
            a.grid(which='major',alpha=.18)
    ax[1,0].set_ylabel(r'$\lambda_k$')
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=4,fontsize=10.5)
    fig.tight_layout(rect=(0,.06,1,1),h_pad=.8)
    fig.savefig(ROOT/'paper/cuts.pdf',bbox_inches='tight',metadata={'CreationDate':None})
    plt.close(fig)
if __name__=='__main__':main()
