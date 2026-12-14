"""Complete all frozen development pools and the five-arm E1 matrix."""
from contact_e1 import B,Q,D,c,r,torch,load,freeze,save,np,repair_background,shield,pulse,Path,extend
from tilt_e1 import change
from contextlib import ExitStack
import json,os,time,sys
F=D.parent/"full_dev"
ARMS={"control":B,"brake":B,"long":Q,"extend":D,"tilt":D/"tilt"}
def main():
    import msvcrt
    lock=(F/"run.lock").open("a+b")
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    proto=load(c.VALIDATION/"EXPERIMENT_PROTOCOL.json")
    audit=load(c.VALIDATION/"logs/history_and_admission.json")
    selected={u["scenario_id"]:u["ordinal"] for u in audit["scenes"]}
    pools=[u for u in audit["selected_pools"] if u["partition"]=="development_evaluation"]
    assert len(pools)==144 and set(x["scenario_id"] for x in pools)==set(proto["evaluation"])
    prior={(t["pool"]["scenario_id"],t["pool"]["seed"],t["i"]) for t in load(B/"plan.json")["tasks"]}
    jobs=[];eligible=set()
    for p in pools:
        sid,s=p["scenario_id"],p["seed"]
        path=c.OLD/"candidate_cache"/sid/f"{s}.json"
        assert r.sha(path)==p["pool_sha256"]
        for i,cs in enumerate(load(path)["candidates"]):
            t=p["candidates"][i]["e1_target"]
            jobs.append(dict(sid=sid,s=s,i=i,o=selected[sid],arm="native",cache=False))
            if t is None or cs["metrics"]["collision_scenario"]:continue
            eligible.add((sid,s,i))
            for arm in ARMS:jobs.append(dict(sid=sid,s=s,i=i,o=selected[sid],arm=arm,cache=(sid,s,i) in prior))
    assert prior<=eligible and len(prior)==17 and len(jobs)==576+5*len(eligible)
    files=[Path(__file__),c.VALIDATION/"EXPERIMENT_PROTOCOL.json",c.VALIDATION/"logs/history_and_admission.json",c.VALIDATION/"rollouts.py",c.REPAIR/"run_repair.py",r.ROOT/"simulator.py",r.ROOT/"research_dynamic/crossing_followup/run_background_repair.py"]+[D.parent/n for n in ("guard_e1.py","contact_e1.py","tilt_e1.py","paired_e1.py")]
    freeze(F/"protocol.json",dict(scope="development only, includes prior tuning; no blind inference",jobs=jobs,files={str(f):r.sha(f) for f in files},primary="ego contact with preassigned target under extend vs long, original area threshold and all failures kept",secondary="kinematics, outer edge, non-target overlaps, E1, jerk. M5 vs M0-M4 descriptive, clustered window bootstrap 4000 Holm",old=proto,arms=list(ARMS)))
    print("planned",len(jobs),len(eligible),len(prior),flush=True)
    r.HERE=F;r.ARCHIVE=c.OLD
    env,planner=r.runtime()
    for root in ARMS.values():
        old=load(root/"logs/runtime.json")
        cur=load(F/"logs/runtime.json")
        assert all(old[k]==v for k,v in cur.items() if k!="sim")
        assert {k:v for k,v in cur["sim"].items() if k!="dataset_path"}=={k:v for k,v in old["sim"].items() if k!="dataset_path"}
    records=load(c.ACQUISITION/"RECORD_MANIFEST.json")["records"]
    P={(u["scenario_id"],u["seed"]):u for u in pools}
    last=None
    # Complete E1 matrix first, then remaining native rows, grouping by window.
    for n,job in enumerate(sorted(jobs,key=lambda j:(j['arm']=='native',j["o"],j["s"],j["i"])),1):
        sid,s,i,o,arm=(job[k] for k in ["sid","s","i","o","arm"])
        p=P[sid,s];key=r.key(sid,s,i)
        file=F/"index"/f"{arm}_{key}.json"
        if file.exists():
            rec=load(file)
            assert rec["job"]==job and r.sha(Path(rec["source"]))==rec["sha"]
            continue
        if job["cache"]:
            root=ARMS[arm]
        else:
            root=F
            if last!=o:
                assert records[o]["scenario_id"]==sid
                geo,_,lanes,frame,_=c.map_input(records[o]);last=o
            with torch.no_grad(),ExitStack() as ctx:
                info={}
                if arm!="native":
                    j=p["candidates"][i]["e1_target"]["target"]
                    info["repair"]=ctx.enter_context(repair_background(env,-1,proto["thresholds"]))
                    if arm=="tilt":info["calls"]=ctx.enter_context(change(env,j))
                    if arm in ("brake","long","extend"):info["pulse"]=ctx.enter_context(pulse(env,j))
                    if arm=="extend":info["extra"]=ctx.enter_context(extend(env,j))
                    if arm in ("long","extend","tilt"):info["guard"]=ctx.enter_context(shield(env,j,.6))
                a=r.execute(env,planner,{"ordinal":o},p,i,geo,lanes,frame,"smoke",arm,proto)
            log=F/"diag"/f"{arm}_{key}.json"
            if not log.exists():save(log,info)
        source=root/"trajectories"/"smoke"/f"{arm}_{key}.json"
        a=load(source)
        assert (a["scenario_id"],a["seed"],a["candidate_id"])==(sid,s,i)
        assert r.sha(root/a["trace_relative"])==a["trajectory_sha256"]
        target=p["candidates"][i]["e1_target"]
        if target:assert a["target"]["decoder_token_id"]==target["decoder_token_id"]
        temp=file.with_suffix(".tmp")
        if temp.exists():raise RuntimeError(str(temp))
        save(temp,dict(job=job,source=str(source),sha=r.sha(source),status=a["status"],evaluation_error=a["evaluation_error"]))
        temp.replace(file)
        print(n,o,s,i,arm,a["steps"],a["status"],bool(a["evaluation_error"]),flush=True)
    print("COMPLETE",len(jobs),flush=True)
if __name__=="__main__":main()
