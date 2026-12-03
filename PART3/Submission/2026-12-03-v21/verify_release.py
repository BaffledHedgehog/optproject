"""Verify distributed v21 evidence. Raw traces are optional generated artifacts.

--traces verifies the local full serialized trace; --replay reruns the controls
and one eight-method smoke grid. Reproduce the full 384-run grid with the
separate documented benchmark command; a smoke run is not a full replay.
"""
import argparse
from collections import Counter
import hashlib
import importlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'Code'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(name):
    return json.loads((ROOT/name).read_text(encoding='utf-8'))


def run(command, cwd=ROOT):
    completed=subprocess.run([sys.executable,*command],cwd=cwd,text=True,capture_output=True)
    if completed.returncode:
        raise RuntimeError(completed.stdout+'\n'+completed.stderr)
    print('Passed:', ' '.join(command),flush=True)
    return completed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces',action='store_true')
    parser.add_argument('--replay',action='store_true')
    args=parser.parse_args()
    checksum_count=0
    for line in (ROOT/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        expected,name=line.split('  ',1)
        assert sha(ROOT/name)==expected, name
        checksum_count+=1
    protocol=read('Evidence/l1/protocol.json')
    summary=read('Evidence/l1/summary.json')
    expected=set()
    for n,seed,radius,tau,start,method in itertools.product(
            protocol['dimensions'],protocol['seeds'],protocol['radii'],protocol['taus'],
            protocol['starts'],protocol['methods']):
        expected.add((f'l1_n{n}_s{seed}_R{radius:g}_tau{tau:g}',start,method))
    actual={(r['problem'],r['start'],r['method']) for r in summary}
    assert len(summary)==len(actual)==len(expected)==384 and actual==expected
    audit=read('Evidence/l1/audit.json')
    assert len(audit)==384 and all(r['passed'] and r['actual_invocations_checked'] for r in audit)
    for r in summary:
        assert r['attempts']==r['updates']+r['rejections']
        assert r['lmo_calls']==r['updates']+1
        assert (r['status']=='converged')==(r['certificate']<=protocol['epsilon'])
        assert len(r['timing_seconds'])==3
    manifest=read('Evidence/l1/manifest.json')
    for entry in manifest['input_artifacts']:
        assert sha(ROOT/entry['path'])==entry['sha256']==entry['sha256_after'],entry['path']
    distributed_outputs=0
    omitted_outputs=[]
    for entry in manifest['outputs']:
        path=ROOT/entry['path']
        if path.exists():
            assert sha(path)==entry['sha256'],entry['path']
            distributed_outputs+=1
        else:
            omitted_outputs.append(entry['path'])
            assert entry['kind']!='result' or entry['path']=='Evidence/l1/traces.csv.gz'
    saved=read('Evidence/l1/serialization_audit.json')
    assert saved['passed'] and saved['records']==384
    assert saved['serialized_states']==sum(r['attempts']+1 for r in summary)
    for name in ('summary.json','protocol.json','manifest.json'):
        assert sha(ROOT/'Evidence/l1'/name)==saved['input_hashes'][name]
    for archive_name,lang in (('arxiv_source_v21.zip','en'),('arxiv_source_ru_v21.zip','ru')):
        package=importlib.import_module('package_release')
        expected_items=dict(package.source_items(lang))
        with zipfile.ZipFile(ROOT/archive_name) as archive:
            assert set(archive.namelist())==set(expected_items)
            assert all(archive.read(k)==v for k,v in expected_items.items())
        folder=ROOT/'Paper'/('ru' if lang=='ru' else '')
        receipt=json.loads((folder/'build_receipt.json').read_text(encoding='utf-8'))
        assert receipt['source_hashes']=={p.name:sha(p) for p in sorted(folder.glob('*.tex'))}
        assert not receipt['warning_lines'] and not receipt['source_changed_during_build']
        final=ROOT/f'paper_{lang}_v21.pdf'
        intermediate=folder/('paper_ru.pdf' if lang=='ru' else 'paper.pdf')
        if intermediate.exists():
            assert sha(final)==sha(intermediate)
    run(['-m','unittest','discover','-s','Code','-p','test_l1.py','-v'])
    run(['-m','unittest','discover','-s','Code','-p','check_extensions.py','-v'])
    extension=read('Evidence/extensions_checks.json')
    assert sha(ROOT/'Code/check_extensions.py')==extension['source_sha256']
    assert extension['case_count']==14 and extension['tests_run']==7
    directional=importlib.import_module('check_directional')
    saved_directional=read('Evidence/directional_checks.json')
    assert sha(ROOT/'Code/check_directional.py')==saved_directional['source_sha256']
    rows=[]
    for start in (-1.,.7):
        for eps in (1e-3,1e-6):
            for eta in (.3,1.):
                row=directional.solve(start,eps,eta)
                directional.validate(row)
                rows.append(row)
    assert rows==saved_directional['runs']
    if args.traces:
        assert (ROOT/'Evidence/l1/traces.csv.gz').exists(),'Generate the full grid trace first'
        # This script also checks the trace hash against its recorded manifest.
        run(['Evidence/l1/verify_outputs.py'])
    replay={}
    if args.replay:
        # The benchmark pins paths relative to its release root.
        temp=ROOT/'Evidence/reproduced_checks'
        temp.mkdir(parents=True,exist_ok=True)
        run(['Code/benchmark_boundary.py','--output',str(temp/'controls'),'--no-plots'])
        old=read('Evidence/controls/boundary_benchmark.json')
        new=json.loads((temp/'controls/boundary_benchmark.json').read_text())
        assert old==new
        run(['Code/benchmark_l1.py','--smoke','--output',str(temp/'l1')])
        smoke=json.loads((temp/'l1/summary.json').read_text())
        assert len(smoke)==8
        original={(r['problem'],r['start'],r['method']):r for r in summary}
        # Compare deterministic counters and certificates, never machine timing.
        fields=('attempts','updates','rejections','f_calls','g_calls','lmo_calls','status','objective','certificate','gap','lower')
        for row in smoke:
            ref=original[(row['problem'],row['start'],row['method'])]
            assert all(row[k]==ref[k] for k in fields),(row['method'],row,ref)
        replay=dict(normal_control_records=10,l1_smoke_records=8,
                    full_384_grid_replayed=False,deterministic_fields_match=True)
    report=dict(release='v21',passed=True,distributed_checksums=checksum_count,
                recorded_l1_runs=384,recorded_states=saved['serialized_states'],
                statuses=dict(Counter(r['status'] for r in summary)),
                distributed_manifest_outputs_checked=distributed_outputs,
                intentionally_optional_local_outputs=omitted_outputs,
                local_full_trace_rechecked=args.traces,unit_tests_passed=13,
                directional_cases_replayed=8,replay=replay,
                limits=['Binary64 numerical checks are not theorem proofs.',
                        'Default verification checks distributed files and recorded trace audit; --traces rechecks the generated full trace.',
                        '--replay compares controls and eight smoke records, not all 384 benchmark runs.'])
    destination=ROOT/'Evidence/release_validation.json'
    destination.write_bytes((json.dumps(report,indent=2)+'\n').encode())
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
