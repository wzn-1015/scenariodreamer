import numpy as np


def moving_threat_target(actors,types,ego,active,invalid):
    """Fixed before test: valid moving vehicle with smallest predicted 5 s gap.

    A parked or initially invalid nearest object is not a trainable adversary.
    Returning None is recorded, never removed from test denominators.
    """
    speed=np.linalg.norm(actors[:,2:4],axis=1)
    displacement=actors[:,:2]-ego[:2]
    distance=np.linalg.norm(displacement,axis=1)
    eligible=(types[:,1]==1)&np.asarray(active)&~np.asarray(invalid)&(speed>=1.)&(distance<=40.)
    candidates=np.flatnonzero(eligible)
    if not len(candidates):return None
    relative=actors[candidates,2:4]-ego[2:4]
    time=np.clip(-(displacement[candidates]*relative).sum(1)/np.maximum((relative*relative).sum(1),1e-8),0,5)
    gap=np.linalg.norm(displacement[candidates]+time[:,None]*relative,axis=1)
    score=gap+.05*distance[candidates]
    return int(candidates[np.argmin(score)])
