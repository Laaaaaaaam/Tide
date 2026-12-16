"""Offline, pinned build setup. No system installation or network fetches."""
from pathlib import Path
import argparse,tarfile,shutil,sys,hashlib,subprocess
here=Path(__file__).resolve().parent
pkg=here.parent
commit='bda530469671'
pin='06cba6362565b6f7c181947b0256ecdb4baaf4107a9d2b1d048b9907eff22b23'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    args=argparse.ArgumentParser()
    args.add_argument('--archive',type=Path,default=pkg.parent/'base.tgz')
    args.add_argument('--out',type=Path,default=pkg/'out')
    a=args.parse_args()
    if sha(a.archive)!=pin:raise RuntimeError('Archive mismatch. Need codeload.github.com/Niko1221/Strata/tar.gz/'+commit)
    folder=a.out.resolve()
    if folder.exists():raise FileExistsError('Need a new output directory; will not overwrite '+str(folder))
    folder.mkdir(parents=True)
    source=folder/('Strata-'+commit)
    with tarfile.open(a.archive,'r:gz') as t:
        t.extractall(path=folder,filter='data')
    cpu=source/'engine/src/kernels/cpu'
    vanilla=folder/'vanilla';vanilla.mkdir()
    for k in ['q4s_cpu_kern.hpp','q4s_unpack.inl','q4s_avx2.cpp']:
        shutil.copyfile(cpu/k,vanilla/k)
    for script in ['patch.py','trim.py','iq.py','q4k.py','dual.py','allow.py','harbor.py','harbor_pipe.py']:
        subprocess.run([sys.executable,str(here/script),str(source)],check=True)
    print('Prepared',source)
if __name__=='__main__':main()
