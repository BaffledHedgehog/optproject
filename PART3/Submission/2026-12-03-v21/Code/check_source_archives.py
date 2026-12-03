"""Compile both source archives in fresh folders and compare rendered PDF text.

Optional publication check: requires PyMuPDF in addition to the scientific
requirements and installed pdflatex/xelatex. No scientific solver is run.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile
import pymupdf

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    fresh=Path(tempfile.mkdtemp(prefix='reproduced_sources_',dir=ROOT/'Evidence')).resolve()
    assert fresh.is_relative_to((ROOT/'Evidence').resolve())
    records={}
    for language,archive_name,engine in (
            ('en','arxiv_source_v21.zip','pdflatex'),
            ('ru','arxiv_source_ru_v21.zip','xelatex')):
        folder=fresh/language
        folder.mkdir()
        archive_path=ROOT/archive_name
        with zipfile.ZipFile(archive_path) as archive:
            assert all((folder/name).resolve().is_relative_to(folder) for name in archive.namelist())
            archive.extractall(folder)
        passes=[]
        for number in range(3):
            command=[engine,'-interaction=nonstopmode','-halt-on-error','-file-line-error']
            if language=='ru' and number<2:
                command.append('-no-pdf')
            command.append('article.tex')
            result=subprocess.run(command,cwd=folder,capture_output=True)
            (folder/f'compile_{number+1}.log').write_bytes(result.stdout+result.stderr)
            assert result.returncode==0,(language,result.stdout[-2000:])
            passes.append(result.returncode)
        log=(folder/'article.log').read_text(errors='replace')
        warnings=[line for line in log.splitlines() if any(word in line for word in
            ('Overfull','Missing character','undefined','multiply defined','Rerun to get','Warning:'))]
        assert not warnings,(language,warnings)
        compiled=pymupdf.open(folder/'article.pdf')
        distributed=pymupdf.open(ROOT/f'paper_{language}_v21.pdf')
        assert len(compiled)==len(distributed)
        assert [p.get_text() for p in compiled]==[p.get_text() for p in distributed]
        records[language]=dict(archive=archive_name,archive_sha256=sha(archive_path),
                               engine=engine,exit_codes=passes,pages=len(compiled),
                               warnings=warnings,text_per_page_matches_distributed_pdf=True,
                               pdf_byte_identity_required=False,
                               figure_paths_resolved=True)
        print(language,'fresh archive build and text comparison passed',len(compiled),'pages',flush=True)
    report=dict(passed=True,source_sha256=sha(Path(__file__)),languages=records,
                scientific_solver_calls=0,
                scope='Fresh archive builds, warning check, exact per-page extracted-text comparison in this environment. Rendered-page inspection is recorded separately.')
    (ROOT/'Evidence/source_archive_validation.json').write_bytes((json.dumps(report,indent=2)+'\n').encode())


if __name__=='__main__':
    main()
