from pathlib import Path
import os,json,hashlib,subprocess,sys,fcntl,csv
stage=Path(__file__).resolve().parent
run=stage.parent.parent
os.chdir(run);os.umask(0o027)
lock=open(run/'launch.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);os.set_inheritable(lock.fileno(),True)
dim=1600 if 'dm1600_' in run.name else 1300
ep=355 if dim==1600 else 1575
cfg=json.loads((run/'config.json').read_text())
assert cfg['model']['width']==dim and cfg['epochs'] in (2400,2800) and cfg['global_batch']==4000
env=os.environ.copy()
if dim==1600:
 roots=['/usr/local/lib/python3.10/dist-packages/nvidia','/home/yangzhe/.local/lib/python3.10/site-packages/nvidia']
 libs=[str(p) for root in roots for p in sorted(Path(root).glob('*/lib'))];env['LD_LIBRARY_PATH']=':'.join(libs+[env.get('LD_LIBRARY_PATH','')])
else:env['LD_LIBRARY_PATH']='/usr/local/lib/python3.10/dist-packages/nvidia/cuda_cupti/lib:'+env.get('LD_LIBRARY_PATH','')
env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',TORCHINDUCTOR_COMPILE_THREADS='2',NVIDIA_TF32_OVERRIDE='0',MPLBACKEND='Agg',PYTHONUNBUFFERED='1')
for key in ['TMPDIR','XDG_CACHE_HOME','MPLCONFIGDIR','TORCH_HOME','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','TORCH_EXTENSIONS_DIR','CUDA_CACHE_PATH']:
 path=run/'cache'/key.lower();path.mkdir(parents=True,exist_ok=True);env[key]=str(path)
src=run/'source_at_launch';data=(run/'data') if dim==1600 else Path('/home/qintian/multi-reasoning/data/chain_4step_6p5m_len31_vocab101_eval10000')
if dim==1600:
 subprocess.run([sys.executable,str(src/'data.py'),'--root',str(data),'--train-size','6500000','--eval-per-group','10000','--seed','2027','--chunk-size','50000'],cwd=src,env=env,check=True)
subprocess.run(['sha256sum','--strict','-c',str(run/'dataset.sha256')],cwd=data,check=True)
assert json.loads((data/'dataset.json').read_text())==cfg['data']
expect='01d50bf9ae820df35e7ec431cb215618b98bdd70f02b042da09a3f5025c440ac' if dim==1600 else 'b8ef35b3fdc7f3ae5c0ffca86fa86b8fbc9a26fc88f1e4c0c07d23bcc5ebb2b4'
ck=(run/'resume355.pt.part') if dim==1600 else Path('/home/qintian/multi-reasoning/runs/chain_4step_3layer_dm1300_dff2600_len31_6p5m_4x4080_batch4000_compile1_seed2031_eval10000_wd0p15_lr1e-4_fp32_20261027/paused_for_4layer_len25_20261107/resume.pt')
assert subprocess.check_output(['sha256sum',str(ck)],text=True).split()[0]==expect
if not (run/'latest.pt').exists():os.link(ck,run/'latest.pt')
subprocess.run([sys.executable,'-c','import sys,torch; s=torch.load(sys.argv[1],mmap=True,map_location="cpu",weights_only=True);assert int(sys.argv[2]) <= s["epoch"] < 2800 and s["optimizer"]["state"] and s["model"] and s["config"]["model"]["width"]==int(sys.argv[3]) and s["config"]["global_batch"]==4000;print("Verified checkpoint",s["epoch"],flush=True)',str(run/'latest.pt'),str(2330),str(dim)],env=env,check=True)
used=set(subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).split())
eligible=[]
for idx,uuid,mem,util in csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines(),skipinitialspace=True):
 if uuid not in used and int(mem)<256 and int(util)==0:eligible.append((int(idx),uuid))
prefer=[4,5,6,7] if dim==1600 else [3,4,5,6]
ordered=sorted(eligible,key=lambda x:(x[0] not in prefer,x[0]))[:4]
assert len(ordered)==4,'Four free GPUs needed'
env['CUDA_VISIBLE_DEVICES']=','.join(x[1] for x in ordered)
print('SELECTED',ordered,flush=True)
(run/'selected_gpus.json').write_text(json.dumps(ordered,indent=2))
subprocess.run([sys.executable,'-c','import torch;assert torch.cuda.device_count()==4;print("CUDA probe", [torch.ones(1,device=f"cuda:{i}").item() for i in range(4)],flush=True)'],env=env,check=True)
args=[sys.executable,'-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=4',str(stage/'train_extend2800.py'),'--run-dir',str(run),'--data-dir',str(data),'--expected-gpus','4','--width',str(dim),'--ffn-width',str(2*dim),'--layers','3','--normalization','prenorm','--initialization','kaiming_uniform_relu_gamma1','--global-batch','4000','--lr','0.0001','--weight-decay','0.15','--precision','fp32','--warmup-epochs','20','--epochs','2800','--lr-schedule-epochs','2000','--extend-from-epochs','2400','--lr-decay-until-epoch','1000','--eval-every','5','--eval-batch','250','--train-eval-size','10000','--train-eval-seed','2027','--seed','2031','--data-residency','gpu','--snapshot-epochs','30','31','32','33','35','--compile-model']
os.chdir(src);os.execve(sys.executable,args,env)
