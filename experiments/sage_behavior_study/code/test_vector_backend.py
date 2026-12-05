import copy,json
import torch
from behavior_incremental import IncrementalTargetIntervention as VectorizedTargetIntervention
from behavior_rollout import make_environment,run_episode
from behavior_lora import adapted_head,adapter_state,merged_head
from study_common import configure_torch,save_json
from behavior_protocol import BEHAVIOR_STORE

configure_torch();cfg,env,policy=make_environment('idm',40)
reference=torch.nn.ModuleDict({'action':env.behaviour_model.model.decoder.predict_action,
                               'rtg':env.behaviour_model.model.decoder.predict_rtg})
before={k:v.detach().cpu().clone() for k,v in reference.state_dict().items()}
result=run_episode(env,policy,'0_2.pkl',4411,capture=True,intervention_class=VectorizedTargetIntervention)
assert len(result['features'])==len(result['rtg_features'])>0
assert len(result['actions'])==len(result['rtg_labels'])
assert result['batch_parity_max_error']<.0005
initial=adapted_head(reference,rank=2,seed=1);state=adapter_state(initial)
zero=merged_head(reference,state,state,.5)
again=run_episode(env,policy,'0_2.pkl',4411,heads=zero,method='weight_mix',capture=True,intervention_class=VectorizedTargetIntervention)
torch.testing.assert_close(torch.as_tensor(result['target_trace']),torch.as_tensor(again['target_trace']),rtol=1e-4,atol=1e-4)
for key,value in reference.state_dict().items():torch.testing.assert_close(value.cpu(),before[key],rtol=0,atol=0)
report={'passed':True,'steps':len(result['actions']),'batch_parity_max_error':result['batch_parity_max_error'],
        'zero_adapter_matches_reference_trajectory':True,'reference_heads_unchanged':True,'seconds':result['seconds']}
save_json(BEHAVIOR_STORE/'vector_backend_verification.json',report);print(json.dumps(report),flush=True)
