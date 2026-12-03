"""Generate the v21 tables and Russian plot from saved complete data only."""
import hashlib
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]


def scientific(value):
    coefficient,exponent=f'{value:.2e}'.split('e')
    return coefficient+r'\cdot10^{'+str(int(exponent))+'}'


def main():
    folder=ROOT/'Evidence/l1'
    aggregates=json.loads((folder/'aggregate.json').read_text(encoding='utf-8'))
    summary=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    references=json.loads((folder/'references.json').read_text(encoding='utf-8'))
    audit=json.loads((folder/'audit.json').read_text(encoding='utf-8'))
    assert len(summary)==384 and len(aggregates)==8 and all(a['records']==48 for a in aggregates)
    columns=('updates','f_calls','g_calls','lmo_calls')
    table=[]
    for row in aggregates:
        raw=[s for s in summary if s['method']==row['method']]
        for key in columns+('seconds',):
            assert row['median_'+key]==statistics.median(s[key] for s in raw)
        values=[f'{row["median_"+key]:g}' for key in columns]
        table.append(row['label']+' & '+str(row['converged'])+'/48 & '+' & '.join(values)+f' & {1000*row["median_seconds"]:.2f}'+r'\\'+'\n')
    table=''.join(table)
    counts=dict(converged=sum(s['status']=='converged' for s in summary),
                capped=sum(s['status']!='converged' for s in summary),
                initially_solved_records=sum(s['initial_optimum'] for s in summary),
                audited_states=sum(s['points'] for s in audit),
                reference_max_width=max(s['gap'] for s in references.values()),
                reference_active=sum(s['active'] for s in references.values()))
    assert counts['converged']==320 and counts['capped']==64
    assert counts['initially_solved_records']==48 and counts['audited_states']==1972624
    width=scientific(counts['reference_max_width'])
    texts={
        'en':('The complete grid contains 384 runs: 320 reach the certificate and 64 exhaust the budget.\n'
              'Six of the 48 starting configurations already satisfy the tolerance, giving 48 initially solved\n'
              'method records; they remain in every summary. Open-loop and Line bisection stop in all 48\n'
              'configurations. Armijo and Backtracking stop in 45 each; Gap-log in 38, Global-$L$ in 37,\n'
              'AC-FW in 36 and Norm-based in 23. Thus no general practical advantage of the logarithmic\n'
              'or backtracking rule is supported by this penalized collection.\n'
              'AC-FW has a small median cost but twelve capped runs; its median is not a guarantee of success.\n'
              'Line bisection pays for many gradients, while Armijo pays for function trials.\n'
              'The conservative analytical norm and uniform curvature bounds also affect the comparison.\n'
              f'The largest diagnostic reference width is ${width}$; {counts["reference_active"]} of the 24\n'
              'reference solutions meet the recorded boundary tolerance. All 1,972,624 saved states pass\n'
              'the trace checks. These are finite observations with machine-dependent timings.\n'),
        'ru':('Полная сетка содержит 384 запуска: в 320 достигнут сертификат, в 64 исчерпан бюджет.\n'
              'Шесть из 48 стартовых конфигураций сразу удовлетворяют точности; это даёт 48 начальных\n'
              'решений с учётом восьми методов. Они включены во все сводки. Open-loop и Line bisection\n'
              'останавливаются во всех 48 конфигурациях; Armijo и Backtracking --- в 45, Gap-log ---\n'
              'в 38, Global-$L$ --- в 37, AC-FW --- в 36, Norm-based --- в 23.\n'
              'Следовательно, эта выборка задач со штрафом не подтверждает общего практического\n'
              'преимущества логарифмического шага или квадратичного подбора.\n'
              'У AC-FW малая медиана затрат сочетается с двенадцатью незавершёнными запусками;\n'
              'она не гарантирует успеха. Бисекция требует многих градиентов, а Armijo ---\n'
              'дополнительных вычислений функции. На сравнение также влияют завышенные\n'
              'аналитические оценки градиентной и равномерной гладкости.\n'
              f'Наибольшая ширина диагностического интервала равна ${width}$; {counts["reference_active"]} из 24\n'
              'опорных решений удовлетворяют записанному допуску активности границы.\n'
              'Все 1\\,972\\,624 сохранённые точки прошли проверки журнала.\n'
              'Это конечные наблюдения; измеренное время зависит от машины.\n')}
    for language,text in texts.items():
        paper=ROOT/'Paper'/('ru' if language=='ru' else '')
        (paper/'l1_table.tex').write_bytes(table.encode('utf-8'))
        (paper/'l1_results.tex').write_bytes(text.encode('utf-8'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with plt.rc_context({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'font.family':'DejaVu Sans'}):
        fig,axes=plt.subplots(1,2,figsize=(7.1,3.2),layout='constrained')
        positions=list(range(8))
        colors=['#166d9a','#999999','#9b6b32','#308b62','#69a1aa','#ab6a87','#8271a4','#bd8b28']
        axes[0].bar(positions,[a['converged'] for a in aggregates],color=colors)
        axes[0].set_ylabel('Сертификаты из 48 запусков')
        axes[0].set_ylim(0,52)
        axes[0].axhline(48,color='.6',linewidth=.6,linestyle='--')
        for i,a in enumerate(aggregates):
            axes[0].text(i,a['converged']+.7,str(a['converged']),ha='center',fontsize=7)
        axes[1].bar(positions,[a['median_seconds'] for a in aggregates],color=colors)
        axes[1].set_yscale('log')
        axes[1].set_ylabel('Медиана времени, с (все запуски)')
        for ax in axes:
            ax.set_xticks(positions,[a['label'] for a in aggregates],rotation=65,ha='right')
            ax.set_axisbelow(True)
            ax.grid(axis='y',alpha=.2,linewidth=.5)
        figure=ROOT/'Paper/figures/comparison_ru.pdf'
        fig.savefig(figure)
        preview=ROOT/'Evidence/layout/comparison_ru.png'
        preview.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(preview,dpi=180)
        plt.close(fig)
    record=dict(generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (folder/'aggregate.json',folder/'summary.json',folder/'references.json',folder/'audit.json')},
                counts=counts,scientific_solver_calls=0)
    (ROOT/'Evidence/report_generation.json').write_bytes((json.dumps(record,indent=2)+'\n').encode())
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    main()
