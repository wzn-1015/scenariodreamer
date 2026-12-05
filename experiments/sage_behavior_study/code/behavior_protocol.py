import json,pathlib
from study_common import ROOT,STORE as STATIC_STORE,initialize_protocol,save_json
BEHAVIOR_STORE=ROOT/'experiments/sage_behavior_study'


def protocol():
    path=BEHAVIOR_STORE/'protocol.json'
    if path.exists():
        result=json.loads(path.read_text())
        if result['version']=='2026-11-30_behavior_v1':
            save_json(BEHAVIOR_STORE/'protocol_v1_original.json',result)
            result['version']='2026-11-30_behavior_v2'
            result['primary_variants'] += [['rtg_control',0.],['rtg_control',-10.]]
            result['transfer_variants'] += [['rtg_control',-10.]]
            result['amendment']='Before training or held-out evaluation: include existing TARGET-ONLY RTG tilting controls. Collection settings unchanged; the one calibration candidate retains its original protocol hash.'
            save_json(path,result)
        if result['version']=='2026-11-30_behavior_v2':
            save_json(BEHAVIOR_STORE/'protocol_v2_original.json',result)
            result['version']='2026-11-30_behavior_v3'
            result['collection_folder']='preferences_moving_v3'
            result['target_selection']='Initially active, not invalid, speed >= 1 m/s, within 40 m; minimize predicted 5 s closest approach + 0.05*initial distance.'
            result['selection_amendment']='Development calibration found the nearest vehicle could be parked/invalid. Superseded collections retained in preferences/; same revised target rule applies to all roles and all held-out methods. No held-out behavior results inspected.'
            save_json(path,result)
        if result['version']=='2026-11-30_behavior_v3':
            save_json(BEHAVIOR_STORE/'protocol_v3_action_only_diagnostic.json',result)
            result['version']='2026-11-30_behavior_v4'
            result['collection_folder']='preferences_joint_v4'
            result['adaptation']='Freeze scene LDM, AE, CtRL-Sim transformer; train rank-8 adapters in Linear layers of BOTH return-selection and action-output heads, applied only to the chosen background vehicle.'
            result['proposal_tilts']=[10.,0.,-10.,-10.]
            result['proposal_biases']=[0.,0.,0.,2.]
            result['joint_amendment']='Before any expert training or held-out behavior evaluation: action-only development had 0 opposing preference pairs among 13 comparable pairs. Broaden proposal coverage through existing RTG control and align both small heads. Retain action-only collection as diagnostic; freeze final protocol before joint collection.'
            result['inference_backend']='Microbatch size 2, frozen-model logits calibrated against sequential inference; keyed Gumbel categorical sampling shared across arms.'
            result['valid_attack_definition']='Target-adversary/ego collision AND corridor/static-vehicle feasibility proxy. Also report any-ego collision separately.'
            result['corridor_proxy']='Target center distance to a lane polyline <= max(2.5m, initial distance + 0.2m); not true drivable-area/road-edge compliance.'
            save_json(path,result)
        if result['version']=='2026-11-30_behavior_v4':
            save_json(BEHAVIOR_STORE/'protocol_v4_before_horizon_alignment.json',result)
            result['version']='2026-11-30_behavior_v5'
            result['test_rollout_steps']=90
            result['test_seeds']=[1001]
            result['robustness_seeds']=[2002]
            result['robustness_scenes']=result['test_scenes'][:15]
            result['robustness_variants']=[['reference',None],['weight_mix',1.],['rtg_control',-10.]]
            result['long_rollout_steps']=400
            result['long_scenes']=result['test_scenes'][:10]
            result['long_variants']=[['reference',None],['weight_mix',.5],['weight_mix',1.],['rtg_control',-10.]]
            result['horizon_amendment']='Before expert training/test: align PRIMARY attack evaluation with the supplied SAGE paper 9-second horizon. Separate prespecified 400-step/40-second route robustness subset; do not interpret 9-second completion as route-planning performance.'
            save_json(path,result)
        if result['version']=='2026-11-30_behavior_v5':
            save_json(BEHAVIOR_STORE/'protocol_v5_startup_window_diagnostic.json',result)
            result['version']='2026-11-30_behavior_v6'
            result['collection_folder']='preferences_interactions_v6'
            result['candidates_per_group']=8
            result['proposal_tilts']=[10.,0.,-10.,-10.,10.,0.,-10.,-10.]
            result['proposal_biases']=[0.,0.,0.,2.,0.,0.,0.,4.]
            result['reference_rollout_steps']=400
            result['context_selection']='First roll out frozen ego/reference traffic for up to 400 steps; save states every 20 steps. Among valid moving vehicles at each saved state, choose minimum reference future 90-step ego gap + 0.01*abs(time-to-closest - 45). Reject initial ego overlap. Restore exact same state/history for every candidate/method.'
            result['context_amendment']='Development startup windows had no target collision in 40 candidates and 0 opposing labels in 35 comparable pairs. Implement the SAGE reference-ego-trajectory first stage and sample actual interaction contexts. Old startup data remains diagnostic; no proposed held-out behavior results inspected.'
            result['counterfactual_control']='Frozen model snapshots exclude model weights. Disk round-trip and exact replay verified before collection.'
            result['inference_backend']='Exact causal prefix/recomputation, calibrated on original logits at initial, full and shifted context. No lower precision or shortened historical context.'
            save_json(path,result)
        return result
    static=initialize_protocol();dev=static['closed_dev']
    result={'version':'2026-11-30_behavior_v1','objective':'Increase valid closed-loop attack success against fixed ego policies, without worsening realism unacceptably.',
        'source_paper':'D:/自动驾驶/papers/2026 Steerable Adversarial Scenario Generation through Test-Time Preference Alignment.pdf',
        'adaptation':'Freeze scene LDM, AE, CtRL-Sim transformer and RTG head; learn rank-8 adapters in all Linear layers of the action head for ONE selected background vehicle.',
        'train_scenes':dev[:10],'validation_scenes':dev[10:],'test_scenes':static['closed_test'],
        'groups_per_scene':1,'candidates_per_group':4,'proposal_biases':[0.,1.,3.,6.],
        'train_rollout_steps':90,'test_rollout_steps':400,'dt':.1,'agent_scale':1.,'simulate_vehicles_only':False,
        'candidate_seed':410001,'test_seeds':[1001,2002],'transfer_seed':3003,
        'rank':8,'learning_rate':.0003,'train_steps':400,'batch_pairs':8,'dpo_beta':.1,'kl_weight':.01,'pair_margin':.1,
        'expert_preference_weights':{'real':.1,'adv':.9},'model_selection':'minimum validation pair loss; no test tuning',
        'primary_policy':'idm','primary_variants':[['reference',None],['weight_mix',0.],['weight_mix',.5],['weight_mix',1.],['probability_mix',.5]],
        'transfer_policy':'rl','transfer_variants':[['reference',None],['weight_mix',.5],['weight_mix',1.]],
        'feasibility':'Centerline-corridor proxy plus no collision with initially near-static background vehicles; explicit proxy because generated map has no true road-edge annotations.',
        'rewards':'SAGE Appendix B.2 collision-time/proximity reward and kinematic/behavior penalties, with recorded implementation constants.',
        'primary_metrics':['ego_collision','target_ego_collision','valid_attack_success','corridor_violation','static_vehicle_collision','realism_penalty','off_route','completed','progress'],
        'negative_controls':['unmodified frozen reference','same-endpoint probability mixing instead of weight mixing','untrained initial adapter exact-reference check'],
        'inference':'Pair by source environment and simulator RNG seed; aggregate seeds within scene before bootstrap.',
        'limitations':['Head-only rather than full DenseTNT HGPO.','No exact drivable-area compliance claim without road-edge geometry.',
                       '10 training and 5 validation source environments; 60 held-out environments.','No expert training success claim until nonempty preference pairs and changed learned adapters are verified.']}
    save_json(path,result);return protocol()
