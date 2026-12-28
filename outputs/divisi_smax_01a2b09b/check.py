from pathlib import Path
import sys,os,torch,cv2
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'tools'))
sys.path.insert(0,str(out.parent/'divisi_lambda_side_01a2b09b'))
os.environ['HF_HUB_OFFLINE']='1'
from run import variants
from eventnet_predict_repaired import header_memory
from eventnet_replay_dev import rp,SEED
from acl_cohorts import OL
from evaluate_eventnet_dual import read_headers,HEAD,KeyNet
from run_eventnet_dual import configure
from divisi_smax import retrieve_smax
assert header_memory.__module__=='divisi_smax'
with torch.inference_mode():
    configure();cv2.setNumThreads(1)
    data=rp.Data()
    ids=data.man['tests'][OL]
    data.prepare(ids)
    for k in [0,5,50]:
        support=sum(data.man['supports'][OL][str(SEED)][:k],[]) if k else data.man['folds'][OL]['train']['480']
        actual=header_memory(data,support,ids,k==50)
        expected=variants(data,support,ids)['direct']
        if k==50:
            model=KeyNet().cuda()
            model.load_state_dict(torch.load(HEAD/str(SEED)/'bigru.pt',weights_only=True,map_location='cpu'))
            learnt=read_headers(model.eval(),data,ids)
            expected={ij:tuple((x+y)*.5 for x,y in zip(pair,learnt[ij])) for ij,pair in expected.items()}
        assert actual.keys()==expected.keys()
        assert all(torch.equal(x,y) for ij in actual for x,y in zip(actual[ij],expected[ij]))
        print(k,len(actual),'headers verified')
