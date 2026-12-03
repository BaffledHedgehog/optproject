"""Package compiled v21 sources and PDFs; do not rerun scientific experiments."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT=Path(__file__).resolve().parent
STAMP=(2026,12,3,12,0,0)
TEMP_SUFFIXES={'.aux','.log','.out','.toc','.xdv','.pyc'}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def zip_bytes(destination, items):
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name, data in sorted(items):
            info=zipfile.ZipInfo(name,STAMP)
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=0o644 << 16
            archive.writestr(info,data)


def source_items(language):
    folder=ROOT/'Paper'/('ru' if language=='ru' else '')
    items=[]
    for path in sorted(folder.glob('*.tex')):
        data=path.read_bytes()
        if language=='ru':
            data=data.replace(b'{../figures/',b'{figures/')
        items.append((path.name,data))
    figure=ROOT/'Paper/figures'/('comparison_ru.pdf' if language=='ru' else 'l1_comparison.pdf')
    items.append(('figures/'+figure.name,figure.read_bytes()))
    engine='xelatex' if language=='ru' else 'pdflatex'
    items.append(('BUILD.txt',(f'Run {engine} -interaction=nonstopmode -halt-on-error article.tex three times.\n'
        'The Russian figure path is flattened from ../figures/ to figures/ for this archive.\n'
        'No scientific computation is needed to compile this manuscript.\n').encode()))
    return items


def distributed_files():
    """Explicit exclusions keep local traces, build debris and working copies out."""
    files=[]
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file():
            continue
        rel=path.relative_to(ROOT).as_posix()
        if any(part=='__pycache__' for part in path.parts) or path.suffix in TEMP_SUFFIXES:
            continue
        if rel in {'SHA256SUMS','package_manifest.json','Evidence/release_validation.json'}:
            continue
        if rel.startswith(('Evidence/layout/','Evidence/editorial/work/','Evidence/l1/smoke/','Evidence/reproduced_')):
            continue
        if rel in {'Paper/paper.pdf','Paper/ru/paper_ru.pdf','Evidence/l1/traces.csv.gz','Evidence/controls/boundary_trace.csv'}:
            continue
        if 'boundary_normal_benchmark.' in rel:
            continue
        if path.suffix=='.zip':
            if path.name not in {'arxiv_source.zip','arxiv_source_ru.zip'}:
                continue
        files.append(path)
    return files


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-traces',action='store_true',help='Include large local raw traces in the generated full bundle')
    args=parser.parse_args()
    receipts={}
    for lang in ('en','ru'):
        folder=ROOT/'Paper'/('ru' if lang=='ru' else '')
        receipt=json.loads((folder/'build_receipt.json').read_text(encoding='utf-8'))
        assert receipt['release']=='v21' and not receipt['warning_lines']
        assert not receipt['source_changed_during_build']
        assert len(receipt['passes'])==3 and all(r['exit']==0 for r in receipt['passes'])
        current={p.name:sha(p) for p in sorted(folder.glob('*.tex'))}
        assert current==receipt['source_hashes'],'Rebuild after editing TeX'
        pdf=folder/('paper_ru.pdf' if lang=='ru' else 'paper.pdf')
        final_pdf=ROOT/f'paper_{lang}.pdf'
        if pdf.exists():
            shutil.copyfile(pdf,final_pdf)
        else:
            # A clean checkout contains the reviewed final PDF, not intermediates.
            layout=json.loads((ROOT/'Evidence/layout_review.json').read_text(encoding='utf-8'))
            assert sha(final_pdf)==layout['languages'][lang]['pdf_sha256']
        archive=ROOT/('arxiv_source_ru.zip' if lang=='ru' else 'arxiv_source.zip')
        zip_bytes(archive,source_items(lang))
        receipts[lang]=dict(pdf=final_pdf.name,sha256=sha(final_pdf),archive=archive.name)
    files=distributed_files()
    (ROOT/'SHA256SUMS').write_bytes((''.join(f'{sha(p)}  {p.relative_to(ROOT).as_posix()}\n' for p in files)).encode())
    reader_files=[p for p in files if not p.relative_to(ROOT).as_posix().startswith(
        ('Evidence/editorial/','Evidence/reviews/')) and p.relative_to(ROOT).as_posix() not in
        {'EDITORIAL_POLICY_RU.txt','Evidence/editorial_tools.json','Evidence/campaign_ledger.json',
         'Evidence/sources_review.txt'}]
    bundle_items=[(p.relative_to(ROOT).as_posix(),p.read_bytes()) for p in reader_files]
    reader_sums=''.join(f'{sha(p)}  {p.relative_to(ROOT).as_posix()}\n' for p in reader_files)
    bundle_items.append(('SHA256SUMS',reader_sums.encode()))
    validation=ROOT/'Evidence/release_validation.json'
    if validation.exists():
        bundle_items.append(('Evidence/release_validation.json',validation.read_bytes()))
    if args.with_traces:
        for name in ('Evidence/l1/traces.csv.gz','Evidence/controls/boundary_trace.csv'):
            path=ROOT/name
            if not path.exists():
                raise FileNotFoundError('Regenerate requested raw trace: '+name)
            bundle_items.append((name,path.read_bytes()))
    bundle=ROOT/'reading_packet.zip'
    zip_bytes(bundle,bundle_items)
    report=dict(release='v21',source_archives=receipts,distributed_files=len(files),
                bundle=dict(path=bundle.name,sha256=sha(bundle),bytes=bundle.stat().st_size,includes_raw_traces=args.with_traces),
                scientific_solver_calls=0,
                source_transform='RU archive figure paths flattened; all other canonical TeX bytes preserved')
    (ROOT/'package_manifest.json').write_bytes((json.dumps(report,indent=2)+'\n').encode())
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
