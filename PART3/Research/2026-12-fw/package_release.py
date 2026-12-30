"""Russian working edition. SHA and ZIP functions adapted from PART3 v21 package_release.py."""
import hashlib
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parent
STAMP=(2026,12,30,12,0,0)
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


def package():
    items=[]
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file() or '__pycache__' in p.parts:continue
        rel=p.relative_to(ROOT).as_posix()
        if p.suffix not in {'.tex','.txt','.md','.pdf','.py','.csv','.json'} or rel=='SHA256SUMS':continue
        items.append((rel,p.read_bytes()))
    manifest=''.join(f'{sha(ROOT/rel)}  {rel}\n' for rel,data in items)
    (ROOT/'SHA256SUMS').write_text(manifest,encoding='utf-8',newline='\n')
    items.append(('SHA256SUMS',manifest.encode()))
    out=ROOT/'FW_checked_sources.zip'
    zip_bytes(out,items)
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        assert set(z.namelist())=={rel for rel,_ in items}
        for line in z.read('SHA256SUMS').decode().splitlines():
            hx,rel=line.split('  ',1)
            assert hashlib.sha256(z.read(rel)).hexdigest()==hx
    print(len(items),'files checked, archive SHA-256:',sha(out))
if __name__=='__main__':package()
