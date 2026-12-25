import tempfile,subprocess,json,os
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.metrics import f1_score
def windows():
 fields=['heart_rate']+[site+'_'+key for site in ('hand','chest','ankle') for key in ['temperature']+[s+'_'+a for s in ('acc16','acc6','gyro','mag') for a in 'xyz']]
 for sid in (105,107):
  z=np.load(Path(os.getenv('PAMAP2_PROCESSED','../adaptive-tinyml/datasets/processed'))/f'subject{sid}.npz');raw=np.column_stack([z[k] for k in fields]);last=-1e10
  for g in np.split(np.arange(len(raw)),np.flatnonzero(np.diff(z['segment_id']))+1):
   x=pd.DataFrame(raw[g]).ffill(limit=100).fillna(0).to_numpy(dtype='f')
   for j in range(0,len(g)-199,100):
    t=z['time_s'][g[j]];yield t-last>1.5,z['activity_id'][g[j]],x[j:j+200];last=t
if __name__=='__main__':
 cls=np.load('models/preprocessing.npz')['classes'];y=[];rs=[];stats={}
 with tempfile.TemporaryFile() as f:
  for r,c,x in windows():f.write(bytes([int(r)])+x.astype('<f4').tobytes());y.append(np.searchsorted(cls,c));rs.append(r)
  for seed in (17,43):
   f.seek(0);run=subprocess.run([f'./replay_{seed}'],stdin=f,capture_output=True,check=True)
   rows=np.frombuffer(run.stdout,dtype=[('margin','<i4'),('label','<i4'),('p','<f4',12),('smoothed','<f8',12)])
   ref=np.load(f'models/adaptive_fallback/seed_{seed}/validation_predictions.npz');prior=np.ones(12)/12;pred=[]
   for r,v in zip(rs,ref['prob']):
    if r:prior.fill(1/12)
    prior=v*(.9*prior+.1/12);prior/=prior.sum();pred.append(prior.argmax())
   assert len(rows)==5011
   stats[seed]=dict(accuracy=(rows['label']==y).mean(),macro_f1=f1_score(y,rows['label'],average='macro'),windows=len(y),arena=run.stderr.decode().strip(),routing_mismatches=int(np.sum((rows['margin']<41)!=ref['fallback'])),raw_label_mismatches=int(np.sum(rows['p'].argmax(1)!=ref['prob'].argmax(1))),filtered_disagreements=np.flatnonzero(rows['label']!=pred).tolist(),max_probability_difference=float(abs(rows['p']-ref['prob']).max()))
   np.savez_compressed(f'results/predictions_{seed}.npz',rows=rows,truth=y)
 Path('results/standalone-results.json').write_text(json.dumps(stats,indent=2))
