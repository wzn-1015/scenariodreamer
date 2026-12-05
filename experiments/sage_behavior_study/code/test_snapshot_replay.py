import json,pathlib
import numpy as np,torch
from study_common import configure_torch,seed_all,save_json
from behavior_rollout import make_environment,stable_seed
from behavior_incremental import IncrementalTargetIntervention
from behavior_snapshots import snapshot,restore
from behavior_protocol import BEHAVIOR_STORE

configure_torch();cfg,env,policy=make_environment('idm',90);seed=91515
seed_all(seed);env.test_files=sorted(env.test_files);obs=env.reset(0);policy.reset(obs)
controller=IncrementalTargetIntervention(env,None,seed)
with torch.no_grad():
    for step in range(40):
        seed_all(stable_seed(seed,'step',env.t));obs,done,info=env.step(policy.act(obs))
        if done:raise RuntimeError('Calibration episode ended before snapshot')
state=snapshot(env,policy,obs);controller.close()
path=BEHAVIOR_STORE/'snapshot_calibration.pt';torch.save(state,str(path));state=torch.load(str(path),weights_only=False)
trajectories=[]
for repeat in range(2):
    obs=restore(env,policy,state);controller=IncrementalTargetIntervention(env,None,seed);trace=[]
    try:
        with torch.no_grad():
            for step in range(10):
                seed_all(stable_seed(seed,'step',env.t));obs,done,info=env.step(policy.act(obs))
                trace.append(np.r_[env.ego_state,env.data_dict['agent'][-1].reshape(-1)])
                if done:break
    finally:controller.close()
    trajectories.append(np.asarray(trace))
np.testing.assert_array_equal(trajectories[0],trajectories[1])
report={'passed':True,'frozen_model_not_serialized':path.stat().st_size<20*1024*1024,
        'snapshot_bytes':path.stat().st_size,'replayed_steps':len(trajectories[0]),'identical_replays':True}
assert report['frozen_model_not_serialized'];save_json(BEHAVIOR_STORE/'snapshot_replay_verification.json',report);print(json.dumps(report),flush=True)
