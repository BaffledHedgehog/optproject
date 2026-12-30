"""Reproduce the two plots in FW_blocks_ru.pdf. Requires Matplotlib."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
from blocks import problems, run

plt.rcParams.update({'font.size':9, 'font.family':'DejaVu Sans','axes.labelcolor':'#143c50',
                     'xtick.color':'#344e5b','ytick.color':'#344e5b','pdf.fonttype':42})
fig,axs = plt.subplots(1,2,figsize=(7.1,2.95),sharey=True)
col = {'FW':'#173e56','BLOCK':'#00796c','AWAY':'#b04918'}
labels = {'FW':'Обычный шаг','BLOCK':'Блоки 1, 2, 4, …','AWAY':'Шаги от вершин'}
tasks = {p[0]:p for p in problems()}
for ax,(task,title,end,tick) in zip(axs,[('edge','Квадратичная функция',56,10),
                                         ('relu','Регрессия ReLU',148,25)]):
    ax.set_title(title,loc='left',pad=8,color='#143c50',fontsize=10,weight='bold')
    ax.set_xlim(0,end)
    ax.set_yscale('log')
    ax.set_ylim(1e-8,1)
    ax.set_xticks(range(0,end+1,tick))
    ax.yaxis.set_major_locator(FixedLocator([10**(-i) for i in range(0,9,2)]))
    ax.grid(which='major',axis='y',color='#d2dfe3',lw=.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=4)
    for s in ax.spines.values():s.set_visible(False)
    ax.set_xlabel('Номер перехода')
    for rule in labels:
        line = []
        first = run(tasks[task],rule,end,record=line)[0]
        ax.plot([pt[0] for pt in line],[pt[2] for pt in line],color=col[rule],
                label=labels[rule],linewidth=1.6,linestyle={'FW':'-','BLOCK':'-','AWAY':'--'}[rule])
        if rule == 'BLOCK':
            k = first[8]
            ax.axvline(k,ls=(0,(2,2)),color='#77a9a3',lw=.85,zorder=.8)
            ax.text(k-2 if task=='relu' else k+1,2e-8,f'На грани с {k}',color=col[rule],
                    fontsize=8,ha='right' if task=='relu' else 'left')
        if first[4] is not None:
            k=first[4]
            ax.scatter([k],[line[k][2]],marker='o',s=18,facecolor=col[rule],
                       edgecolor='white',linewidth=.65,zorder=3)
    ax.axhline(1e-4,color='#708392',ls=(0,(2,3)),lw=.8,zorder=.5)
axs[0].set_ylabel(r'Зазор $G_k$')
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=3,fontsize=9)
fig.subplots_adjust(left=.116,bottom=.28,right=.99,top=.88,wspace=.13)
fig.savefig(Path(__file__).resolve().parents[1]/'tex/block_plot.pdf',
            metadata={'CreationDate':None,'ModDate':None})
