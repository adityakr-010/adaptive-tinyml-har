from pathlib import Path
import tensorflow as tf,numpy as np,flatbuffers,json
from tensorflow.lite.python import schema_py_generated as sc
changes={}
for seed in (17,43):
 for kind in ('full_tcn','adaptive_fallback'):
  p=Path(f'models/{kind}/seed_{seed}/model.tflite');m=sc.ModelT.InitFromObj(sc.Model.GetRootAsModel(p.read_bytes(),0))
  it=tf.lite.Interpreter(model_path=str(p),experimental_preserve_all_tensors=True,experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
  it.allocate_tensors();d=it.get_input_details()[0];it.set_tensor(d['index'],np.zeros(d['shape'],'int8'));it.invoke()
  changes[kind+str(seed)]={}
  for d in it.get_tensor_details():
   i=d['index']
   if i>=len(m.subgraphs[0].tensors):continue
   t=m.subgraphs[0].tensors[i]
   if not np.array_equal(t.shape,d['shape']):changes[kind+str(seed)][i]=[t.shape.tolist(),d['shape'].tolist()];t.shape=d['shape']
   t.shapeSignature=None
  b=flatbuffers.Builder(0);b.Finish(m.Pack(b),b'TFL3')
  Path(f'src/generated/{kind}_{seed}.cc').write_text('alignas(16) extern const unsigned char model_data[]={'+','.join(map(str,b.Output()))+'};\n')
Path('results/shape_changes.json').write_text(json.dumps(changes,indent=2))
