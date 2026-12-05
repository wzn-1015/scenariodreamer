"""Evaluate pilot outputs with the user's original Dreamer agent metric functions."""
import argparse,csv,hashlib,json,os,pathlib,pickle,sys
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
ROOT=pathlib.Path('D:/scenario-dreamer') if os.name=='nt' else pathlib.Path('/mnt/d/scenario-dreamer')
sys.path.insert(0,str(ROOT));os.environ['PROJECT_ROOT']=str(ROOT)
from utils.metrics_helpers import compute_agent_metrics


def load(path):
    with path.open('rb') as f:return pickle.load(f)


def unified(scene):
    return {'vehicles':scene['agent_states'][np.asarray(scene['agent_types']).argmax(1)==0],
            'lanes':scene['road_points']}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--result-dir',type=pathlib.Path,default=HERE/'outputs/sage_ldm_pilot')
    args=parser.parse_args();out=args.result_dir;report=json.loads((out/'report.json').read_text())
    # Add an explicitly optimization-aligned control-accuracy diagnostic to old
    # pilot outputs as well; no resampling or cherry-picking occurs here.
    for row in report['rows']:
        seed=row['seed'];actor=row['target_actor'];anchor=row['anchor'];w=row['intensity']
        base=load(out/f'seed_{seed}_original_ldm_0.00.pkl')['agent_states']
        scene=load(out/f'seed_{seed}_{row["method"]}_{w:.2f}.pkl')
        direction=base[actor,:2]-base[anchor,:2];dist=np.linalg.norm(direction)
        desired=base[actor,:2]-w*direction/max(dist,1e-8)*min(2.,dist*.25)
        row['requested_position_error_m']=float(np.linalg.norm(scene['agent_states'][actor,:2]-desired))
    for group in report['summary']:
        errors=[r['requested_position_error_m'] for r in report['rows'] if r['method']==group['method'] and r['intensity']==group['intensity']]
        group['requested_position_error_m_mean']=float(np.mean(errors))
        group['requested_position_error_m_std']=float(np.std(errors))
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    for filename,records in [('metrics.csv',report['rows']),('summary.csv',report['summary'])]:
        with (out/filename).open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
    seeds=sorted({r['seed'] for r in report['rows']})
    manifest=load(ROOT/'metadata/waymo_eval_set.pkl')
    names=[str(x).replace('\\','/').split('/')[-1] for x in manifest['files'][:len(seeds)]]
    gt_paths=[ROOT/'scenario_dreamer_ae_preprocess_waymo/test'/name for name in names]
    if len(gt_paths)!=len(seeds) or any(not p.is_file() for p in gt_paths):
        raise RuntimeError('Required first pilot reference subset is missing; do not silently substitute')
    gt=[unified(load(p)) for p in gt_paths]
    results=[]
    for method,w in [(m,w) for m in ('latent','output_mix','random_latent') for w in (0.,.5,1.)]:
        scenes=[unified(load(out/f'seed_{seed}_{method}_{w:.2f}.pkl')) for seed in seeds]
        values=compute_agent_metrics(scenes,gt)
        if any(not np.isfinite(v) for v in values.values()):raise RuntimeError('Nonfinite official diagnostic metric')
        results.append({'method':method,'intensity':w,'metrics':values})
    payload={'protocol':'Official Dreamer compute_agent_metrics on pilot subset only',
        'paper_benchmark_reproduced':False,'generated_seeds':seeds,
        'reference_selection':'first N entries of original metadata/waymo_eval_set.pkl; no tuning',
        'reference_files':[{'name':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in gt_paths],
        'notes':['JSD retains original repository scaling. Collision is percent of all vehicles pooled across scenes.',
                 'Only five generated scenes and five reference entries; no paper-scale accuracy or significance claim.'],
        'results':results}
    (out/'official_agent_metrics.json').write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,3.8))
    for method in ('latent','output_mix','random_latent'):
        group=[r for r in report['summary'] if r['method']==method]
        for ax,key,label in zip(axes,['requested_position_error_m','target_center_distance_m','target_lane_point_distance_m'],
                                ['Requested position error (m)','Target-anchor center distance (m)','Nearest lane sample distance (m)']):
            ax.errorbar([r['intensity'] for r in group],[r[key+'_mean'] for r in group],
                        yerr=[r[key+'_std'] for r in group],marker='o',capsize=3,label=method)
            ax.set_xlabel('Intensity');ax.set_ylabel(label)
    axes[0].legend();fig.suptitle('5 actual Scenario Dreamer LDM samples; mean +/- SD across generated seeds')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=150);plt.close(fig)
    print(json.dumps(payload,indent=2))


if __name__=='__main__':main()
