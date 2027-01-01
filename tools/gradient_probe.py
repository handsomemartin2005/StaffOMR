"""Integrated-gradient attribution for pitch and duration at one frozen event."""
from pathlib import Path
import sys,json
import numpy as np
import torch
import xml.etree.ElementTree as ET
D=Path(__file__).resolve().parent
R=D.parent
sys.path.insert(0,str(R/'tools'))
from acl_cohorts import load,sha,validate,OL
from eventnet_predict_dual import setup,support_ids,header_memory
from eventnet_replay_controls import model,SEED,DEST
from acl_ol_memory import Context
from staff_query_model import predict_strip,DIM
KEY='OLiMPiC_test_000'; STAFF=1; X,Y=440,60
BASE = DEST / "fixed_runs" / OL / f"{SEED}_480"
D=R/"outputs/visual_asymmetry"
D.mkdir(parents=True,exist_ok=True)
def cpu(x): return x.detach().cpu().numpy()
def add_batch(idx,n,device):
    out=idx.repeat(n,1)
    out[:,0]=torch.arange(n,device=device).repeat_interleave(len(idx))
    return out
def integrated_gradients(net,mem,inp,idx,pos,target,competitor,key,steps=2048):
    baseline=torch.zeros_like(inp)
    accumulated=torch.zeros_like(inp)
    with torch.no_grad():
        full=net(inp,mem,event_indices=idx,native=inp)[1]
        empty=net(baseline,mem,event_indices=idx,native=baseline)[1]
        if key=='pitch':
            full_margin=full['pitch'][pos].flatten()[target]-full['pitch'][pos].flatten()[competitor]
            empty_margin=empty['pitch'][pos].flatten()[target]-empty['pitch'][pos].flatten()[competitor]
        else:
            full_margin=full['typ'][pos,target]-full['typ'][pos,competitor]
            empty_margin=empty['typ'][pos,target]-empty['typ'][pos,competitor]
    for start in range(0,steps+1,4):
        alphas=torch.linspace(start/steps,min((start+3)/steps,1),min(4,steps+1-start),device=inp.device)
        batch=(baseline+alphas[:,None,None,None]*(inp-baseline)).detach().requires_grad_(True)
        _,attrs,_=net(batch,mem.expand(len(batch),-1,-1),event_indices=add_batch(idx,len(batch),inp.device),native=batch)
        if key=='pitch':
            scores=attrs['pitch'].flatten(1)
        else:
            scores=attrs['typ']
        margin=scores[pos::len(idx),target]-scores[pos::len(idx),competitor]
        grad=torch.autograd.grad(margin.sum(),batch,retain_graph=False,create_graph=False)[0]
        weights=torch.ones(len(alphas),device=inp.device)
        if start==0: weights[0]=.5
        if start+len(alphas)-1==steps: weights[-1]=.5
        accumulated += (grad.detach()*weights[:,None,None,None]).sum(0,keepdim=True)
    mean_grad=accumulated/steps
    attributions=(inp-baseline)*mean_grad
    completeness=float(attributions.sum()-(full_margin-empty_margin))
    return cpu(attributions[0,0]),float(mean_grad.abs().max()),float(torch.linalg.vector_norm(attributions)),float(empty_margin),float(full_margin),completeness
def run():
    assert torch.is_grad_enabled()
    data=setup(); ids=data.man['tests'][OL]
    assert KEY in ids and len(ids)==34
    row=data.rows[KEY];validate(row)
    ref=R/row['reference']
    notes=[n for n in ET.parse(ref).findall(".//measure[@number='11']/note") if n.findtext('voice')=='6' and n.findtext('staff')=='2']
    note=notes[4]
    assert [note.findtext(k) for k in ('pitch/step','pitch/alter','pitch/octave','type','stem')]==['E','-1','3','16th','down']
    data.prepare(ids); support=support_ids(data,5)
    bank=header_memory(data,support,ids,False)
    (_,j,im,_),mem=data.cache[KEY][STAFF]
    assert j==STAFF
    arrays={}; result={'source':row['image'],'source_sha256':sha(R/row['image']),'reference':row['reference'],'reference_sha256':sha(ref),'system':KEY,'measure':11,'staff':2,'voice':6,'xy':[X,Y],'reference_pitch':'E-flat 3','reference_duration':'sixteenth','checkpoint_condition':'joint5 / VSM / one view / 120 updates','baseline':'all-zero, ink-free tile in the predictor input domain','candidates':'Each model retains its own unmasked tile candidates (local peaks above 0.06), with header and memory fixed.','integrated_gradients':{'steps':2048,'quadrature':'trapezoidal integration on 2049 uniformly spaced alpha values from ink-free baseline to input','outputs':'For pitch, joint log probability of Eb3 minus that of E3 at a fixed row. For duration, sixteenth-note typ logit minus eighth-note typ logit.'},'models':{}}
    for arm in ('grammar','dual'):
        folder = BASE / arm / "mixed5"
        assert load(folder.parent / "adaptation.json")["support"] == support
        weights = folder / "selected.pt"
        assert sha(weights) == load(folder / "result.json")["training"]["checkpoint"]
        frozen = [e for e in load(folder / "fixed_predictions.json")[KEY] if e[3] == j and e[0] >= .25]
        params=torch.load(weights,map_location='cpu',weights_only=True)
        net=model(arm,SEED).eval(); net.load_state_dict(params['model'],strict=True)
        ctx=Context(net);ctx.c,ctx.k=bank[KEY,j]
        captured=[]
        hook=net.event_interaction.register_forward_hook(lambda m,a,z:captured.append(a[1].detach().clone()))
        with torch.no_grad(): out=predict_strip(net,im,mem[None])
        hook.remove()
        events=[[s,p,str(d),j,x,y,a] for s,p,d,x,y,a in out if s>=.25]
        assert len(events)==len(frozen) and all(a[1:]==b[1:] for a,b in zip(events,frozen))
        target_event=next(e for e in events if e[4:6]==[X,Y])
        tile=X//192; left=tile*192-32
        inp=torch.as_tensor(im[:,left:left+256],device='cuda').float()[None,None]/255
        idx=captured[0][captured[0][:,0]==tile].clone();idx[:,0]=0
        pos=int(torch.where((idx[:,1]==Y//4)&(idx[:,2]==(X-left)//4))[0].item())
        with torch.no_grad():
            _,attrs,_=net(inp,mem[None],event_indices=idx,native=inp)
            pitch=attrs['pitch'][pos].flatten()
            ptarget, pcompetitor = 6, 7  # E-flat and E-natural at the reference staff position
            dtarget=2 # quarter-index mapping: typ=2 is 16th in attrs_to_event
            dcompetitor=3 # typ=3 is eighth
            pmargin=float(pitch[ptarget]-pitch[pcompetitor])
            dmargin=float(attrs['typ'][pos,dtarget]-attrs['typ'][pos,dcompetitor])
        maps={}
        for key,t,c in [('pitch',ptarget,pcompetitor),('duration',dtarget,dcompetitor)]:
            ig,maxgrad,norm,empty_margin,full_margin,completeness=integrated_gradients(net,mem[None],inp,idx,pos,t,c,key,2048)
            arrays[arm+'_'+key+'_ig']=ig
            maps[key]=dict(target_logit_index=t,competitor_logit_index=c,clean_margin=pmargin if key=='pitch' else dmargin,blank_baseline_margin=empty_margin,max_abs_input_gradient=maxgrad,ig_l1=float(np.abs(ig).sum()),ig_signed_sum=float(ig.sum()),completeness_error=completeness)
        result['models'][arm]=dict(checkpoint_sha256=sha(weights),staff_candidates=int(len(idx)),target_event=target_event,pitch=maps['pitch'],duration=maps['duration'])
        print(arm,maps,flush=True)
    result['arrays']=str(D/'integrated_gradients.npz')
    np.savez_compressed(D/'integrated_gradients.npz',**arrays)
    result['arrays_sha256']=sha(D/'integrated_gradients.npz')
    (D/'gradient_evidence.json').write_text(json.dumps(result,indent=2),encoding='utf8')
if __name__=='__main__': run()
