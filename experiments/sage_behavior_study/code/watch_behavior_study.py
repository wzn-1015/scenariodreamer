"""Show the running experiment's real progress in VS Code's terminal."""
import json,pathlib,time

store=pathlib.Path('D:/scenario-dreamer/experiments/sage_behavior_study')
print('CtRL-Sim SAGE experiment live progress / 实验实时进度',flush=True)
print('Statistics below describe saved artifacts; setup success is not model improvement.',flush=True)
last=None
while True:
    try:
        p=json.loads((store/'protocol.json').read_text())
        status=json.loads((store/'pipeline_status.json').read_text())
        counts={split:len(list((store/p['collection_folder']/split).glob('*.pt'))) for split in ('train','validation')}
        count_eval=len(list((store/'evaluation').glob('**/*.pt')))
        summary={'stage':status['stage'],'train_trajectories':f"{counts['train']}/{len(p['train_scenes'])*p['candidates_per_group']}",
                 'validation_trajectories':f"{counts['validation']}/{len(p['validation_scenes'])*p['candidates_per_group']}",
                 'trained_experts_verified':(store/'training_summary.json').exists(),'saved_evaluation_episodes':count_eval}
        progress=sorted(store.glob('progress_*.json'),key=lambda x:x.stat().st_mtime,reverse=True)
        if progress:
            latest=progress[0];summary['latest_progress_file']=latest.name;summary['latest']=json.loads(latest.read_text())
        encoded=json.dumps(summary,ensure_ascii=False)
        if encoded!=last:print(time.strftime('%H:%M:%S'),encoded,flush=True);last=encoded
        if status['stage']=='complete':print('All prespecified experiments complete. Read results_report_zh.md.',flush=True);break
        if status['stage']=='failed':print('Pipeline error:',status.get('error'),flush=True);break
    except (FileNotFoundError,json.JSONDecodeError) as error:print('Waiting for experiment state:',str(error),flush=True)
    time.sleep(15)
