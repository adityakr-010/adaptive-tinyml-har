from pathlib import Path
import hashlib,json,numpy as np
p=Path(__file__).resolve().parents[1];m=p/'models'
for k,v in json.loads((m/'SHA256.json').read_text()).items():assert hashlib.sha256((m/k).read_bytes()).hexdigest()==v,k
g=np.load(m/'gaussian_23.npz');n=np.load(m/'preprocessing.npz')
def export(f,name,ar,t):
 a=np.asarray(ar).ravel();f.write(f'static const {t} {name}[]={{'+','.join(float(x).hex()+'f' if t=='float' else str(int(x)) for x in a)+'};\n')
with (p/'src/params.h').open('w') as f:
 for k,t in [('centers','int8_t'),('weights','int16_t'),('bias','float'),('scale','float'),('ws','float'),('bw','float')]:export(f,k,g[k],t)
 for k,t in [('columns','int'),('cheap_positions','int'),('mean','float'),('sd','float'),('ema','float')]:export(f,k,n[k],t)
for seed in (17,43):
 with (p/f'src/generated/fallback_{seed}.cc').open('w') as f:
  f.write('#include <stdint.h>\nalignas(16) extern const uint8_t fallback_model[]={'+','.join(map(str,(m/f'adaptive_fallback/seed_{seed}/model.tflite').read_bytes()))+'};\nextern const unsigned fallback_size=sizeof(fallback_model);\n')
with (p/'src/trig.h').open('w') as f:
 for fn in (np.sin,np.cos):export(f,fn.__name__+'200',fn(2*np.pi*np.arange(200)/200),'float')
