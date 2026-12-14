"""Append three deterministic native batches of four to each frozen K=4 pool."""

from hashlib import sha256
import json
from pathlib import Path
import pickle
import random
import sys
import tempfile
import time
from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parent
ROOT=HERE.parents[3]
VALIDATION=OLD/"closed_loop_validation_v1"
REPAIR=OLD/"closed_loop_repair_v1"
sys.path[:0]=[str(OLD),str(VALIDATION)]
from candidates import score_geometry, OVERRIDES, torch, baseline_loading, prepare, encode, scene_input, choose_reference, ACQUISITION, load, save


def seed_for(window,seed,block):
    return int.from_bytes(sha256(f"WOMD-k16-v1|{window}|{seed}|{block}".encode()).digest()[:4],"big")


def fingerprint(states,classes):
    rounded=np.round(np.asarray(states,dtype="<f8"),5)
    rows=np.column_stack((rounded,np.asarray(classes)))
    return sha256(np.asarray(sorted(map(tuple,rows)),dtype="<f8").tobytes()).hexdigest()


def register():
    p=HERE/"EXPERIMENT_PROTOCOL.json"
    old=load(OLD/"EXPERIMENT_PROTOCOL.json")
    smoke=load(REPAIR/"EXPERIMENT_PROTOCOL.json")
    admission=load(VALIDATION/"logs"/"history_and_admission.json")
    assert load(REPAIR/"summary.json")["continuity_state_gate"] and len(smoke["smoke_ids"])==8
    assert all(s in {x["scenario_id"] for x in old["selection"]["selected"] if x["partition"]=="tuning"} for s in smoke["smoke_ids"])
    spec={"windows":smoke["smoke_ids"],"seeds":old["seeds"],"K":16,"K4":4,"expected_new_candidates":288,
          "batch_size":4,"pools":24,"append_stream":"SHA256 domain WOMD-k16-v1|scenario_id|seed|block, blocks 1–3",
          "static_selectors":"unchanged M0=C0 M1=C1 M2=D M3=C3 M4=B M5=C4, frozen weight .25",
          "threshold_source":"research_dynamic/EXPERIMENT_PROTOCOL.json and prepare_cohort.py",
          "events":{"E1":"unchanged choose_target", "E2":"uniquely assigned adjacent approach with documented neighbor span and route successor convergence; existing merge thresholds",
                    "E3":"unambiguous directed proper centerline crossing not shared merge; existing heading, ETA, distance thresholds"},
          "closed_loop_gate":"higher any-event eligible pool count and higher raw M2/M5 choice disagreement; corresponding events only with matched role and geometry",
          "paired_bootstrap":{"resamples":4000,"seed":261223,"cluster":"source window (three seeds nested)","holm":"per static/dynamic family"},
          "never_run_formal_576":True,"history_hashes":{p.name:sha256(p.read_bytes()).hexdigest() for p in
                (OLD/"EXPERIMENT_PROTOCOL.json",REPAIR/"completion.json",VALIDATION/"logs"/"history_and_admission.json")}}
    if p.exists():
        assert load(p)==spec
    else:
        save(p,spec)
    return spec,admission


def run():
    spec,admission=register()
    # The recorded K4 primary pair contains only 4 distinct jointly eligible windows.
    assert load(REPAIR/"summary.json")["e1"]["M5_M2"]["distinct_candidate_both_eligible_windows"]==4
    manifest=load(ACQUISITION/"RECORD_MANIFEST.json")["records"]
    archived={(r["scenario_id"],r["seed"]):r for r in admission["selected_pools"]}
    scenes={r["scenario_id"]:r for r in admission["scenes"]}
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg=baseline_loading.config(OVERRIDES)
    model=baseline_loading.load_inference_ldm(cfg).requires_grad_(False)
    native_forward=model.diff_model.forward
    for sid in spec["windows"]:
        ordinal=scenes[sid]["ordinal"]
        row=manifest[ordinal]
        lanes,actors,ego,frame,index=scene_input(row)
        graph,a,_,_=prepare(lanes,actors,ego,cfg.ae.dataset)
        ref=choose_reference(ego,lanes)
        condition=encode(model,graph,ordinal)
        condition_hash=sha256(condition["lane_mu"].tobytes()).hexdigest()
        with tempfile.TemporaryDirectory(prefix="womd_exp16_") as folder:
            for k in range(4):
                (Path(folder)/f"validation.tfrecord-00003-of-00150_{ordinal}_0_{index}_{k}.pkl").write_bytes(pickle.dumps(condition))
            for seed in spec["seeds"]:
                path=OLD/"candidate_cache"/sid/f"{seed}.json"
                arch=archived[sid,seed]
                assert sha256(path.read_bytes()).hexdigest()==arch["pool_sha256"]
                old=load(path)["candidates"]
                home=HERE/"candidate_cache"/sid
                full=home/f"{seed}.json"
                if full.is_file():
                    continue
                seen={fingerprint(c["all_native_agent_states"],c["classes"]) for c in old}
                expanded=[]; seen_latents=set()
                for block in range(1,4):
                    part=home/f"{seed}_block{block}.json"
                    trial_seed=seed_for(sid,seed,block)
                    if part.is_file():
                        block_rows=load(part)
                    else:
                        random.seed(trial_seed); np.random.seed(trial_seed); torch.manual_seed(trial_seed); torch.cuda.manual_seed_all(trial_seed)
                        latent=[]
                        def observe(data,mode):
                            aout,lout=native_forward(data,mode=mode)
                            assert torch.equal(data["lane"].latents,lout) and "latents" not in data["agent"]
                            for i in range(4):
                                p=aout[data["agent"].batch==i].detach().cpu().numpy().tobytes()
                                q=lout[data["lane"].batch==i].detach().cpu().numpy().tobytes()
                                latent.append(sha256(p+q).hexdigest())
                            return aout,lout
                        t=time.perf_counter()
                        generated_at=datetime.now(timezone.utc).isoformat()
                        with patch.object(model.diff_model,"forward",side_effect=observe):
                            raw=model.generate(mode="lane_conditioned",num_samples=4,batch_size=4,conditioning_path=folder,
                                               return_samples=True,cache_samples=False,visualize=False)
                        assert len(raw)==len(latent)==4
                        block_rows=[]
                        for j,sample in enumerate(raw.values()):
                            out,labels=sample["agent_states"],sample["agent_types"].argmax(axis=1)
                            cid=4*block+j
                            assert len(out)==len(a) and labels[0]==0
                            block_rows.append({"index":cid,"metrics":score_geometry(out,labels,lanes,frame,ref),
                                   "all_native_agent_states":out.tolist(),"classes":labels.tolist(),"decoded_lane_points":sample["road_points"].tolist(),
                                   "latent_sha256":latent[j],"snapshot_sha256":fingerprint(out,labels),
                                   "condition_sha256":condition_hash,"generation_seed":trial_seed,"generated_at_utc":generated_at})
                        save(part,block_rows)
                        print("APPEND",ordinal,seed,block,round(time.perf_counter()-t,2),flush=True)
                    for c in block_rows:
                        assert c["snapshot_sha256"] not in seen and c["latent_sha256"] not in seen_latents
                        seen.add(c["snapshot_sha256"]); seen_latents.add(c["latent_sha256"])
                    expanded.extend(block_rows)
                save(full,{"scenario_id":sid,"ordinal":ordinal,"seed":seed,"archived_pool_sha256":arch["pool_sha256"],
                           "frozen_archived_relative":f"candidate_cache/{sid}/{seed}.json","archived_candidate_count":4,
                           "additions":expanded})


if __name__=="__main__":
    run()
