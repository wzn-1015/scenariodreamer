import sys,json,gzip,hashlib,random,tempfile,pickle
from generate_k16 import HERE,ACQUISITION,torch,np,baseline_loading,OVERRIDES,scene_input,prepare,choose_reference,encode,score_geometry,load,save,Path
from prepare import map_input,snapshot_input,choose_target
sys.path.insert(0,str(ACQUISITION))
import womd_acquire as w
F=HERE/"fresh_eval"
seeds=[261213,261214,261215]
def main():
    F.mkdir(exist_ok=True)
    manifest=load(ACQUISITION/"RECORD_MANIFEST.json")
    path=Path(manifest["shards"][0]["local_path"])
    spec=dict(shard=path.name,exclude_prefix=128,filter="WOMD map and tracks, no duplicate incl prefix (OverlapIndex), valid map and model input; first clean E1 per scenario in seed then decoder order, stop on first passing batch",seeds=seeds,K=4,arms=["native","control","tilt","route","brake","long","extend"],primary="extend vs long, actual overlap ego and assigned leader. All selected windows retained, two-sided exact paired test",secondary="other overlaps, kinematics, edge evidence, valid E1, TTC. Holm for six comparisons per exploratory endpoint",source="single validation shard, window-level replication only",protocol=load(HERE.parent/"closed_loop_validation_v1/EXPERIMENT_PROTOCOL.json"))
    if not (F/"design.json").exists():save(F/"design.json",spec)
    assert load(F/"design.json")==spec
    if not (F/"rows.json").exists():
        idx=w.OverlapIndex();rows=[];cls=w.scenario_class()
        with path.open("rb") as stream:
            for o,payload in w.records(stream):
                rec=cls.FromString(payload)
                d,v=w.map_and_tracks(rec)
                row=dict(record_index=o,scenario_id=rec.scenario_id,record_id=str(o),raw_sha256=hashlib.sha256(payload).hexdigest(),**d)
                fragments=w.moving_fragments(v)
                dup=idx.compare(row,fragments);idx.remember(row,fragments)
                if o<128:
                    assert manifest["records"][o]["scenario_id"]==rec.scenario_id
                    continue
                if dup or not row["map_and_vehicle_tracks_complete"]:row["exclude"]=str(dup or "incomplete")
                else:
                    dest=F/"raw"/f"{o}.json.gz";dest.parent.mkdir(exist_ok=True)
                    with gzip.open(dest,"wt",encoding="utf8") as f:json.dump(w.serialize(rec),f,allow_nan=False)
                    row["derived_path"]=str(dest)
                rows.append(row)
                if o%10==0:print("record",o)
        save(F/"rows.json",rows)
    torch.set_num_threads(2);torch.set_float32_matmul_precision("highest")
    cfg=baseline_loading.config(OVERRIDES)
    model=baseline_loading.load_inference_ldm(cfg).requires_grad_(False)
    cohort=[]
    for row in load(F/"rows.json"):
        sid,o=row["scenario_id"],row["record_index"]
        file=F/"selection"/f"{o}.json"
        z=dict(o=o,sid=sid,batches=[],reason=row.get("exclude","no eligible candidate"))
        if file.exists():cohort.append(load(file));continue
        if "exclude" not in row:
            try:
                geo,_,_,_,_=map_input(row)
                lanes,actors,ego,frame,index=scene_input(row)
                ref=choose_reference(ego,lanes)
                graph,a,_,_=prepare(lanes,actors,ego,cfg.ae.dataset)
                if len(a)<2:raise ValueError("too few agents")
                condition=encode(model,graph,o)
            except (ValueError,IndexError,AssertionError) as e:z["reason"]="input "+repr(e)
            else:
                with tempfile.TemporaryDirectory() as temp:
                    for k in range(4):
                        (Path(temp)/f"validation.tfrecord-00003-of-00150_{o}_0_{index}_{k}.pkl").write_bytes(pickle.dumps(condition))
                    for s in seeds:
                        dest=F/"candidate_cache"/sid/f"{s}.json"
                        if not dest.exists():
                            random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
                            raw=model.generate(mode="lane_conditioned",num_samples=4,batch_size=4,conditioning_path=temp,return_samples=True,cache_samples=False,visualize=False)
                            assert len(raw)==4
                            cs=[]
                            for i,sample in enumerate(raw.values()):
                                out=sample["agent_states"];labels=sample["agent_types"].argmax(axis=1)
                                assert len(out)==len(a)
                                try:
                                    cs.append(dict(index=i,metrics=score_geometry(out,labels,lanes,frame,ref),all_native_agent_states=out.tolist(),classes=labels.tolist()))
                                except ValueError as e:cs.append(dict(index=i,error=repr(e)))
                            save(dest,dict(scenario_id=sid,seed=s,candidates=cs))
                        items=[]
                        for q in load(dest)["candidates"]:
                            t=None
                            if "error" not in q and not q["metrics"]["collision_scenario"]:
                                try:
                                    sim,_,ids=snapshot_input(q,geo,frame)
                                    t=choose_target(sim)
                                    if t:t["decoder_token_id"]=ids[t["target"]]
                                except ValueError as e:print("invalid",o,s,q["index"],e)
                            items.append(dict(e1_target=t))
                        z["batches"].append(s)
                        chosen=next((i for i,q in enumerate(items) if q["e1_target"]),None)
                        if chosen is not None:
                            z.update(reason="included",i=chosen,pool=dict(scenario_id=sid,seed=s,pool_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),candidates=items))
                            break
        save(file,z);cohort.append(z);print("window",o,z["reason"],flush=True)
    if not (F/"cohort.json").exists():save(F/"cohort.json",cohort)
    assert load(F/"cohort.json")==cohort
    print("selected",sum("pool" in z for z in cohort),len(cohort))
if __name__=="__main__":main()
