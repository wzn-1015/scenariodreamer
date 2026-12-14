from full_audit import *
from collections import Counter
c=Counter();hashes={}
rows=load(F/"all_runs.json")
assert len(rows)==796 and len({key(x) for x in rows})==796 and {key(x) for x in rows}=={key(j) for j in plan["jobs"]}
for path,h in plan['files'].items():assert sha(Path(path))==h
for x in rows:
 idx=load(F/"index"/(key(x)+'.json'));f=Path(idx["source"])
 assert sha(f)==idx["sha"]
 a=load(f)
 assert sha(f.with_suffix(".npz"))==a["trajectory_sha256"]==x["trace_sha256"]
 assert x["measured"] and a["initial_errors"]["all_actor_state_bitwise_equal"]
 if x['steps']==1:c[str(a['native_terminal'].get('completed'))]+=1
 if x["hit_yield"] or x["valid_yield"]:print(key(x),a['metrics']['edge_roles'],a['native_terminal'])
 assert hashes.setdefault((x['sid'],x['s'],x['i']),x['initial_hash'])==x['initial_hash']
print(len(rows),len(hashes),c)
dump(F/'verification.json',dict(indexed=len(rows),unique_keys=len(hashes),one_step_complete=c,cached=sum(x['cache']for x in rows),verified=True))
