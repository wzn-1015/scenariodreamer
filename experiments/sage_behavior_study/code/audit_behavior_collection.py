import itertools,json
import torch
from behavior_protocol import protocol,BEHAVIOR_STORE

p=protocol();folder=BEHAVIOR_STORE/p.get('collection_folder','preferences')/'train'
records=[torch.load(str(path),map_location='cpu',weights_only=False) for path in folder.glob('*.pt')]
empty=sum(len(r['features'])==0 for r in records)
records=[r for r in records if len(r['features'])]
scenes=sorted({r['scene'] for r in records});comparable=disagree=0;role_pairs={'real':0,'adv':0}
for scene in scenes:
    group=[r for r in records if r['scene']==scene]
    for a,b in itertools.combinations(group,2):
        ma,mb=a['metrics'],b['metrics'];signs={}
        for role,w in p['expert_preference_weights'].items():
            if ma['feasible']!=mb['feasible']:signs[role]=1 if ma['feasible'] else -1
            elif ma['feasible']:
                gap=(w*ma['adversarial_reward']-(1-w)*ma['realism_penalty'])-(w*mb['adversarial_reward']-(1-w)*mb['realism_penalty'])
                if abs(gap)>p['pair_margin']:signs[role]=1 if gap>0 else -1
            if role in signs:role_pairs[role]+=1
        if len(signs)==2:comparable+=1;disagree+=signs['real']!=signs['adv']
report={'trajectories':len(records),'scene_groups':len(scenes),'comparable_preference_pairs':comparable,
        'empty_no_target_records':empty,
        'opposing_preference_pairs':disagree,'role_pair_counts':role_pairs,
        'target_collision_trajectories':sum(r['metrics']['target_ego_collision'] for r in records),
        'feasible_trajectories':sum(r['metrics']['feasible'] for r in records)}
print(json.dumps(report,indent=2))
