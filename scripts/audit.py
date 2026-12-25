from pathlib import Path
import json,zipfile,numpy as np,hashlib
from collections import Counter
nb=next(Path('../upload').glob('notebook*(1).ipynb'));cells=json.loads(nb.read_bytes())['cells']
p=Path('models');m=json.loads((p/'manifest.json').read_text())
with zipfile.ZipFile(p/'adaptive_fallback/seed_17/model.keras') as z:l=json.loads(z.read('config.json'))['config']['layers']
def arrays(path):return {k:v.tolist() for k,v in np.load(path).items()}
Path('results/audit.json').write_text(json.dumps(dict(notebook_sha256=hashlib.sha256(nb.read_bytes()).hexdigest(),cells=len(cells),model_manifest=m,preprocessing=arrays(p/'preprocessing.npz'),layers=[{k:v for k,v in q['config'].items() if k in ('name','filters','kernel_size','dilation_rate','units','activation','padding','batch_shape')} for q in l],quantization=json.loads((p/'adaptive_fallback/seed_17/quantization.json').read_text())),indent=2))
