"""Mutable simulator snapshots; frozen models/datasets are never copied/saved."""
import copy

ENV_FIXED={'cfg','ctrl_sim_dset','behaviour_model','action_map'}
BEHAVIOR_FIXED={'model','dset','cfg_model','cfg_dataset','predict','process_predicted_rtg'}
POLICY_FIXED={'cfg','env','policy'}


def mutable_fields(obj,fixed):
    return {key:value for key,value in obj.__dict__.items()
            if key not in fixed and not key.startswith('_prefix_') and not callable(value)}


def snapshot(env,policy,obs):
    # One deepcopy preserves aliases, e.g. policy.scenario_dict == env's dict.
    return copy.deepcopy({'env':mutable_fields(env,ENV_FIXED),
                          'behavior':mutable_fields(env.behaviour_model,BEHAVIOR_FIXED),
                          'policy':mutable_fields(policy,POLICY_FIXED),'obs':obs})


def restore(env,policy,state):
    restored=copy.deepcopy(state)
    for obj,key,fixed in [(env,'env',ENV_FIXED),(env.behaviour_model,'behavior',BEHAVIOR_FIXED),(policy,'policy',POLICY_FIXED)]:
        for name in list(mutable_fields(obj,fixed)):del obj.__dict__[name]
        obj.__dict__.update(restored[key])
    return restored['obs']
