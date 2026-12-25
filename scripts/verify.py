"""Run from port. Uses the original processed PAMAP2 validation subjects."""
import ctypes as C,numpy as np,pandas as pd,json,tensorflow as tf
from pathlib import Path
from scipy.special import softmax
p=Path('models');prep=np.load(p/'preprocessing.npz');cls=prep['classes']
lib=C.CDLL('./pipeline.so');a=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')
lib.features.argtypes=[a,C.c_int,a];lib.route.argtypes=[a,C.c_int,a,a];lib.fallback_input.argtypes=[a,a]
seeds=(17,43);nets=[];refs=[];results=[]
for seed in seeds:
 d=p/f'adaptive_fallback/seed_{seed}';it=tf.lite.Interpreter(model_path=str(d/'model.tflite'));it.allocate_tensors()
 nets.append((it,it.get_input_details()[0],it.get_output_details()[0]));refs.append(np.load(d/'validation_predictions.npz'));results.append([])
state=np.zeros((4,192),'f');truth=[];flags=[];resets=[];gold=[]
fields=['heart_rate']+[f'{site}_{k}' for site in ['hand','chest','ankle'] for k in ['temperature']+[s+'_'+axis for s in ('acc16','acc6','gyro','mag') for axis in 'xyz']]
for sid in (105,107):
 z=np.load(f'../adaptive-tinyml/datasets/processed/subject{sid}.npz');raw=np.column_stack([z[k] for k in fields]);last=-1e10
 for g in np.split(np.arange(len(raw)),np.flatnonzero(np.diff(z['segment_id']))+1):
  sig=pd.DataFrame(raw[g]).ffill(limit=100).fillna(0).to_numpy(dtype='f')
  for j in range(0,len(g)-199,100):
   ix=g[j];t=z['time_s'][ix];reset=t-last>1.5;last=t;x=np.ascontiguousarray(sig[j:j+200]);v=np.zeros(192,'f');prob=np.empty(12,'f')
   lib.features(x,0,v);margin=lib.route(v,int(reset),state,prob);flag=margin<41
   if flag:lib.features(x,1,v);lib.fallback_input(v,state)
   if len(gold)<8 or (flag and not any(item[1] for item in gold)):gold.append((x.copy(),flag,margin,state.copy()))
   for n,(it,di,do) in enumerate(nets):
    pred=prob.copy()
    if flag:
     s,b=di['quantization'];it.set_tensor(di['index'],np.rint(state[None]/s+b).clip(-128,127).astype('int8'));it.invoke();s,b=do['quantization'];pred=softmax((it.get_tensor(do['index'])[0].astype('f')-b)*s)
    results[n].append(pred)
   flags.append(flag);truth.append(np.searchsorted(cls,z['activity_id'][ix]));resets.append(reset)
np.savez_compressed('results/golden.npz',x=np.stack([e[0] for e in gold]),margin=[e[2] for e in gold],fallback=[e[1] for e in gold],state=np.stack([e[3] for e in gold]))
out={}
for n,seed in enumerate(seeds):
 probs=np.array(results[n]);ref=refs[n];prior=np.ones(12)/12;pred=[]
 for r,v in zip(resets,probs):
  if r:prior.fill(1/12)
  prior=v*(.9*prior+.1/12);prior/=prior.sum();pred.append(prior.argmax())
 out[seed]=dict(windows=len(pred),accuracy=np.mean(np.array(pred)==truth),fallback=int(sum(flags)),route_mismatches=int(np.sum(ref['fallback']!=flags)),unfiltered_class_mismatches=int(np.sum(probs.argmax(1)!=ref['prob'].argmax(1))),max_probability_difference=float(abs(probs-ref['prob']).max()))
Path('results/verification.json').write_text(json.dumps(out,indent=2));print(out)
for seed in seeds:
 assert out[seed]['route_mismatches']==out[seed]['unfiltered_class_mismatches']==0
 assert abs(out[seed]['accuracy']-json.loads((p/f'adaptive_fallback/seed_{seed}/result.json').read_text())['accuracy'])<1e-12
