"""Generate the figure on step geometry from a fresh run, not fitted rates."""
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
from halving import solve

OUT = Path(__file__).resolve().parents[1] / "tex" / "square_plot.pdf"


def grad(x):
    X, Y = x[0]+1, x[1]
    c = 1/(2*math.hypot(X,Y)**1.5)
    return c*X, c*Y


def lmo(g):
    return 0., -1. if g[1] >= 0 else 1.


def trajectory(limit):
    history = []

    def store(index,x,ratio,restarts,width,fresh):
        gradient = grad(x)
        s = lmo(gradient)
        lam = .75*ratio/(2*math.hypot(*gradient)*math.dist(x,s)**2)
        assert abs(lam-((x[0]+1)*x[0]+(1+abs(x[1]))*abs(x[1])) /
                   (2*math.hypot(x[0]+1,x[1])*(x[0]**2+(1+abs(x[1]))**2))) < 1e-14
        history.append((index,ratio,lam,fresh,x[0]))

    solve((1.,.4),grad,lmo,.5,1.5,.75,0.,budget=110,m_init=limit,observe=store)
    return history


def main():
    before, after = trajectory(111), trajectory(8)
    assert all(not x[3] and x[4]>0 for x in before)
    assert [x[0] for x in after if x[3]]==[10]
    assert all(x[4]==0 for x in after[9:])
    assert before[:9]==after[:9] and after[9][1]>after[0][1]
    assert min(x[0] for x in after if x[1]<=1e-4)==65
    navy, green, orange = "#143C50", "#008477", "#B65422"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"text.color":navy,
                         "axes.labelcolor":navy, "xtick.color":navy,"ytick.color":navy,
                         "pdf.fonttype":42,"mathtext.fontset":"dejavusans"})
    fig,axes = plt.subplots(1,2,figsize=(7.55,3.0))
    fig.subplots_adjust(left=.085,right=.983,bottom=.19,top=.74,wspace=.31)
    for i,ax in enumerate(axes,1):
        for run, color, label in ((before,navy,'Обычные шаги'), (after,green,'Перезапуск HALVE')):
            ax.plot([x[0] for x in run],[x[i] for x in run],lw=1.65,
                    color=color,label=label,zorder=3)
        ax.set_yscale('log')
        ax.set_xlim(1,110)
        ax.set_ylim(1e-8,1.4)
        ax.yaxis.set_major_locator(FixedLocator([10.**(-j) for j in range(0,9,2)]))
        ax.set_xticks([1,20,40,60,80,100])
        ax.set_xlabel('Номер запроса',fontsize=8.5,labelpad=2)
        ax.grid(axis='y',color="#D2E0E2",lw=.5)
        ax.tick_params(length=0,pad=3,labelsize=8)
        ax.spines[['right','top']].set_visible(False)
        for side in ['bottom','left']:
            ax.spines[side].set_color('#9FB9BD')
        ax.axvline(10,ls=':',lw=.85,color=orange)
        ax.scatter(10,after[9][i],s=22,color=orange,edgecolor='white',linewidth=.6,zorder=5,
                   label='Переход на ребро')
        ax.set_title((r'Текущий зазор $G/\gamma$',r'Коэффициент направления $\lambda$')[i-1],
                     loc='left',size=9.6,color=navy,weight='bold',pad=6)
    axes[0].axhline(1e-4,ls='--',color='#81999e',lw=.8)
    axes[0].scatter(65,after[64][1],color=green,s=13,zorder=4)
    axes[0].annotate('65',xy=(65,after[64][1]),xytext=(7,5),textcoords='offset points',
                     color=green,weight='bold',size=8.5)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',
               frameon=False,ncol=3,fontsize=8.7,bbox_to_anchor=(.5,1.018))
    fig.savefig(OUT,metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)
    print("Restart at query 10. First hit at 65. Wrote", OUT.name)


if __name__=="__main__":
    main()
