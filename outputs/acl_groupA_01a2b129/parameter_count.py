from pathlib import Path
import json, hashlib, math
import h5py
D=Path(__file__).resolve().parent
rows=[]
for arm in ('Zeus','Zeus5'):
    checkpoint=D/f'{arm}.h5'
    trainable=nontrainable=0
    def visit(name,obj):
        global trainable,nontrainable
        if not isinstance(obj,h5py.Dataset): return
        count=math.prod(obj.shape)
        if name.endswith(('/moving_mean:0','/moving_variance:0')): nontrainable+=count
        else: trainable+=count
    with h5py.File(checkpoint,'r') as f: f.visititems(visit)
    rows.append(dict(arm=arm,checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                     trainable_parameters=trainable,nontrainable_batchnorm_statistics=nontrainable,
                     total_stored_elements=trainable+nontrainable))
assert rows[0]['trainable_parameters']==rows[1]['trainable_parameters']==6081198
payload=dict(method='sum HDF5 model-weight tensor elements, excluding BatchNorm moving_mean and moving_variance',rows=rows)
(D/'parameter_count.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
print(json.dumps(payload,indent=2))
