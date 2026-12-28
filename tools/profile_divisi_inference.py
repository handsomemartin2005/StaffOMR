"""Profile native, one-system inference via PyTorch's peak live tensor counter."""
import argparse, gc, sys
from pathlib import Path
import torch,cv2
from acl_cohorts import ROOT,O,D,OL,DO,KO,load,save,sha

BUDGET=O/'acl_budget_01a2b129'
DEST=O/'divisi_peak_memory'
def measure(arm,ds,k):
    m=load(D/'manifest.json')
    assert m['frozen']==sha(O/'ten_per_dataset/manifest.json')
    sample=m['tests'][ds][0]
    r=m['rows'][sample]
    assert sha(ROOT/r['image'])==r['image_sha256']
    torch.cuda.empty_cache()
    if arm=='SMT':
        sys.path.insert(0,str(O/'five_domain_transfer'))
        torch.set_float32_matmul_precision('high')
        from train_smt import SMTConfig,SMTModelForCausalLM,image_batch
        base=O/('acl_groupA_01a2b129' if ds==OL else 'divisi_external_'+ds)
        ck=base/('SMT5.pt' if k else 'SMT.pt')
        net=SMTModelForCausalLM(SMTConfig(**load(base/'smt_config.json')))
        net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
        net=net.cuda().eval()
        im=cv2.imread(str(ROOT/r['image']),0)
        h,w=im.shape
        factor=min(128/h,1024/w)
        im=cv2.resize(im,(max(16,round(factor*w)),max(16,round(factor*h))),interpolation=cv2.INTER_AREA)
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=net.predict(image_batch([0],{0:im}),convert_to_str=True)[0]
        n=len(out)
    else:
        from eventnet_dual import DualEventNet
        from eventnet_dual_domains import source
        from eventnet_source_rest_fit import folder
        from acl_transfer import Data
        from evaluate_eventnet_dual import header_memory,with_memory
        plan=load(BUDGET/'plan.json')[ds]
        seed=plan['seed']
        torch.set_float32_matmul_precision('highest' if ds==OL else 'high')
        if ds==OL: ck=(D/'eventnet_dual/joint_rests/models/mixed5/dual' if k else folder('dual'))/'selected.pt'
        else: ck=BUDGET/ds/'5/dual/adapt.pt' if k else source(ds,'dual',seed)/'selected.pt'
        state=torch.load(ck,weights_only=True,map_location='cpu')
        net=DualEventNet()
        net.load_state_dict(state.get('model',state))
        net=net.cuda().eval()
        data=Data()
        support=sum(plan['groups'][:5],[]) if k and ds!=DO else m['folds'][ds]['train']['480']
        data.prepare(support)
        torch.cuda.reset_peak_memory_stats()
        data.prepare([sample])
        bank=header_memory(data,support,[sample],False)
        out=with_memory(net,data,[sample],bank,k==0)[-1]
        n=len(out[sample])
    torch.cuda.synchronize()
    peak=torch.cuda.max_memory_allocated()
    info=dict(sample=sample,image=r['image_sha256'],arm=arm,shots=k,peak_bytes=peak,device=torch.cuda.get_device_name(),
              checkpoint=sha(ck),driver=sha(Path(__file__)),torch=str(torch.__version__),output_length=n,
              parameters=sum(p.numel() for p in net.parameters() if p.requires_grad))
    print(ds,arm,k,sample,peak/2**20,n,flush=True)
    save(DEST/ds/f'{arm}{k}.json',info)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('arm',choices=['SMT','Divisi'])
    args=ap.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with torch.inference_mode():
        for ds in (OL,DO,KO):
            for k in (0,5):
                gc.collect()
                measure(args.arm,ds,k)
