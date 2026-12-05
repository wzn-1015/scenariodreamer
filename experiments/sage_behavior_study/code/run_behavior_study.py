"""Resume the complete, prespecified CtRL-Sim preference experiment."""
import argparse,ctypes,json,os,pathlib,subprocess,sys,time

HERE=pathlib.Path(__file__).resolve().parent
STORE=pathlib.Path('D:/scenario-dreamer/experiments/sage_behavior_study')


def alive(pid):
    if os.name!='nt':return pathlib.Path(f'/proc/{pid}').exists()
    kernel=ctypes.windll.kernel32
    handle=kernel.OpenProcess(0x00100000,False,int(pid))
    if not handle:return False
    try:return kernel.WaitForSingleObject(handle,0)==258
    finally:kernel.CloseHandle(handle)


def write_status(stage,**kwargs):
    STORE.mkdir(parents=True,exist_ok=True)
    row={'stage':stage,'master_pid':os.getpid(),'updated_unix':time.time(),**kwargs}
    dest=STORE/'pipeline_status.json';temp=dest.with_suffix('.tmp')
    temp.write_text(json.dumps(row,indent=2)+'\n',encoding='utf-8');temp.replace(dest)
    print(json.dumps(row),flush=True)


def group(stage,commands):
    stamp=time.strftime('%Y%m%d_%H%M%S');logs=STORE/'logs';logs.mkdir(parents=True,exist_ok=True)
    workers=[]
    for index,command in enumerate(commands):
        log=logs/f'{stage}_{index}_{stamp}.log';stream=log.open('w',encoding='utf-8')
        process=subprocess.Popen([sys.executable,'-X','utf8',str(HERE/command[0]),*command[1:]],
            cwd=str(HERE),stdout=stream,stderr=subprocess.STDOUT,
            env={**os.environ,'PYTHONUNBUFFERED':'1','PYTHONUTF8':'1'})
        workers.append((process,stream,log));print('START',stage,index,'pid',process.pid,'log',str(log),flush=True)
    while True:
        running=[p.pid for p,_,_ in workers if p.poll() is None]
        write_status(stage,running_pids=running,log_files=[str(log) for _,_,log in workers])
        if not running:break
        time.sleep(20)
    failed=[]
    for process,stream,log in workers:
        stream.close()
        if process.returncode:
            failed.append(str(log));print(log.read_text(encoding='utf-8',errors='replace')[-6000:],flush=True)
    if failed:raise RuntimeError(f'{stage} failed; inspect {failed}. Completed artifacts retained for resuming.')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--wait-pids',nargs='*',type=int,default=[])
    args=parser.parse_args()
    if not 1<=args.workers<=3:raise ValueError('Laptop protocol supports 1 to 3 workers')
    lock=STORE/'pipeline_status.json'
    if lock.exists():
        previous=json.loads(lock.read_text())
        if previous.get('master_pid')!=os.getpid() and alive(previous.get('master_pid',0)):
            raise RuntimeError('An experiment pipeline is already running; see pipeline_status.json')
    try:
        while any(alive(pid) for pid in args.wait_pids):
            write_status('waiting_for_existing_training_collection',running_pids=[pid for pid in args.wait_pids if alive(pid)])
            time.sleep(20)
        if not (STORE/'training_summary.json').is_file():
            for split in ('train','validation'):
                group('collect_'+split,[['collect_behavior_preferences.py','--split',split,'--shard',str(i),'--shards',str(args.workers)] for i in range(args.workers)])
            group('train_experts',[['train_behavior_experts.py']])
        for policy,suite in [('idm','primary'),('rl','primary'),('idm','robustness'),('idm','long')]:
            group('evaluate_'+policy+'_'+suite,[['evaluate_behavior_experts.py','--policy',policy,'--suite',suite,
                '--shard',str(i),'--shards',str(args.workers)] for i in range(args.workers)])
            group('interim_analysis',[['analyze_behavior_study.py']])
        group('final_analysis',[['analyze_behavior_study.py','--require-all']])
        write_status('complete',report=str(STORE/'results_report_zh.md'))
    except BaseException as error:
        write_status('failed',error=repr(error));raise


if __name__=='__main__':main()
