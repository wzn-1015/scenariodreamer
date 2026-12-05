"""Scene-level paired inference; incomplete result grids are an error."""
from collections import Counter
import numpy as np

RATE_METRICS=('eligible','ego_collision','target_ego_collision','valid_attack_success',
              'feasible','corridor_violation','static_vehicle_collision','off_route','completed')
MEAN_METRICS=('realism_penalty','adversarial_reward','kinematic_penalty','behavior_penalty',
              'min_target_ego_center_distance_m','progress_in_window',
              'mean_speed_mps','mean_abs_acceleration_mps2','mean_abs_yaw_rate_rps')


def require_complete(expected,observed):
    counts=Counter(observed);missing=expected-set(counts);extra=set(counts)-expected
    duplicates=[key for key,count in counts.items() if count!=1]
    if missing or extra or duplicates:
        raise ValueError(f'Incomplete or duplicated evaluation: missing={len(missing)}, extra={len(extra)}, duplicates={len(duplicates)}')


def paired_difference(treatment,reference,seed=90210,replicates=10000):
    a,b=np.asarray(treatment,dtype=float),np.asarray(reference,dtype=float)
    if a.shape!=b.shape or a.ndim!=1 or not len(a):raise ValueError('Need nonempty matched scene arrays')
    difference=a-b
    if not np.isfinite(difference).all():raise ValueError('Nonfinite matched differences')
    rng=np.random.default_rng(seed)
    boot=difference[rng.integers(0,len(a),size=(replicates,len(a)))].mean(1)
    return {'difference':float(difference.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),
            'scenes':len(a),'bootstrap_replicates':replicates,'resampling_unit':'source_scene',
            'interpretation':'Exploratory paired bootstrap interval; no multiplicity-adjusted significance claim.'}


def summarize_method(metrics):
    result={}
    for name in RATE_METRICS:
        # Ineligible attacks count as failures; other proxy rates are also
        # accompanied by the eligibility denominator, never silently dropped.
        values=[bool(row.get(name,False)) for row in metrics]
        result[name]={'rate':float(np.mean(values)),'count':sum(values),'denominator':len(values)}
    for name in MEAN_METRICS:
        values=[float(row[name]) for row in metrics if row.get(name) is not None and np.isfinite(row[name])]
        result[name]={'mean':float(np.mean(values)) if values else None,'denominator':len(values)}
    eligible=[row for row in metrics if row.get('eligible',False)]
    result['valid_attack_conditional_on_eligible']={'rate':float(np.mean([r.get('valid_attack_success',False) for r in eligible])) if eligible else None,
        'denominator':len(eligible)}
    return result
