from full_stats import F,P,load,key,plan
from pathlib import Path
from full_audit import sha
import zipfile,hashlib,csv
def pack(path,files):
    checks=[]
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for file,arc in files:
            z.write(file,arc);checks.append(sha(file)+"  "+arc)
        z.writestr('SHA256SUMS.txt','\n'.join(checks))
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        assert len(set(z.namelist()))==len(files)+1
        print(path.name,len(files),path.stat().st_size)
tex=(F/"tables.tex").read_text()
assert tex.count(r"\begin{table*}")==tex.count(r"\end{table*}")==4
for a in tex.split(r"\begin{tabular}{")[1:]:
    n=len(a.split('}')[0])
    assert all(l.count('&')==n-1 for l in a.split(r"\end{tabular}")[0].splitlines() if '&' in l)
for f,n in [('all_runs',796),('selectors',864),('contact_times',220)]:
    with (F/(f+'.csv')).open(encoding='utf-8-sig') as file:assert len(list(csv.DictReader(file)))==n
files=[(f,f.name) for f in sorted(F.iterdir()) if f.suffix in ('.csv','.json','.md','.tex','.log')]+[(f,'scripts/'+f.name) for f in sorted(P.glob('*.py'))]+[(F/'logs/runtime.json','runtime.json')]
pack(F/'experiment_results.zip',files)
traces=[]
for j in plan["jobs"]:
    src=Path(load(F/'index'/(key(j)+'.json'))["source"])
    for f in [src,src.with_suffix('.npz')]:traces.append((f,j['arm']+'/'+f.name))
pack(F/'trajectories_796.zip',traces)

