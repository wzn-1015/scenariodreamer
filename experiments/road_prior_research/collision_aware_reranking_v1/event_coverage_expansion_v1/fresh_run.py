from full_run import *
from run import intervention
import run,msvcrt
F=D.parent/"fresh_eval"
def run_all():
    lock=(F/"run.lock").open("a+b")
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    spec=load(F/"design.json");proto=spec["protocol"]
    rows={x["record_index"]:x for x in load(F/"rows.json")}
    cohort=[z for z in load(F/"cohort.json") if "pool" in z]
    assert len({z["sid"] for z in cohort})==len(cohort)>0
    jobs=[dict(sid=z["sid"],s=z["pool"]["seed"],i=z["i"],o=z["o"],arm=arm,cache=False) for z in cohort for arm in spec["arms"]]
    files=[Path(__file__),F/"design.json",F/"cohort.json",F/"rows.json",Path(run.__file__),c.VALIDATION/"rollouts.py",c.REPAIR/"run_repair.py",r.ROOT/"simulator.py",r.ROOT/"research_dynamic/crossing_followup/run_background_repair.py"]+[D.parent/n for n in ("new_windows.py","guard_e1.py","contact_e1.py","tilt_e1.py","paired_e1.py")]
    freeze(F/"protocol.json",dict(jobs=jobs,files={str(f):r.sha(f) for f in files},old=proto))
    r.HERE=F;r.ARCHIVE=F
    env,planner=r.runtime()
    last=None
    for n,job in enumerate(jobs):
        sid,s,i,o,arm=(job[k] for k in ["sid","s","i","o","arm"])
        p=cohort[n//len(spec["arms"])]["pool"]
        key=r.key(sid,s,i)
        file=F/"index"/f"{arm}_{key}.json"
        if file.exists():
            rec=load(file)
            assert rec["job"]==job and r.sha(Path(rec["source"]))==rec["sha"]
            continue
        if last!=o:
            assert rows[o]["scenario_id"]==sid
            geo,_,lanes,frame,_=c.map_input(rows[o]);last=o
        with torch.no_grad(),ExitStack() as ctx:
            info={}
            if arm!="native":
                j=p["candidates"][i]["e1_target"]["target"]
                info["repair"]=ctx.enter_context(repair_background(env,-1,proto["thresholds"]))
                if arm=="tilt":info["calls"]=ctx.enter_context(change(env,j))
                if arm=="route":
                    env.scenario_dict={"route":geo["route"]}
                    info["route"]=ctx.enter_context(intervention(env,j,"route_near",sid,s))
                if arm in ("brake","long","extend"):info["pulse"]=ctx.enter_context(pulse(env,j))
                if arm=="extend":info["extra"]=ctx.enter_context(extend(env,j))
                if arm in ("long","extend","tilt","route"):info["guard"]=ctx.enter_context(shield(env,j,.6))
            a=r.execute(env,planner,{"ordinal":o},p,i,geo,lanes,frame,"smoke",arm,proto)
        log=F/"diag"/f"{arm}_{key}.json"
        if not log.exists():save(log,info)
        source=F/"trajectories"/"smoke"/f"{arm}_{key}.json"
        assert r.sha(F/a["trace_relative"])==a["trajectory_sha256"]
        assert a["target"]["decoder_token_id"]==p["candidates"][i]["e1_target"]["decoder_token_id"]
        temp=file.with_suffix(".tmp")
        save(temp,dict(job=job,source=str(source),sha=r.sha(source)));os.replace(temp,file)
        print(n+1,len(jobs),o,arm,a["steps"],a["status"],a["evaluation_error"],flush=True)
    print("COMPLETE",len(jobs))
if __name__=="__main__":run_all()
