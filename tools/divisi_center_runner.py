"""Run the locked center protocol with native 2-D OpenCV grayscale reads.
Ultralytics replaces cv2.imread globally with a function that adds a channel
axis to grayscale images. Restore the original reader before creating Data.
"""
import cv2
native=cv2.imread
import run_divisi_center_swaps as cs
cv2.imread=native
import argparse
from pathlib import Path
import torch

def execute(kind,ds):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    base=cs.OUT/kind/ds
    source=cs.sha(Path(cs.__file__))
    config=dict(runner=cs.sha(Path(__file__)),driver=source,opencv=cv2.__version__,
                reader='native cv2.IMREAD_GRAYSCALE')
    marker=base/'reader.json'
    if marker.exists():assert cs.load(marker)==config
    else:cs.save(marker,config)
    if (base/'protocol.json').exists():
        assert cs.load(base/'protocol.json')['driver']==source
    if ds==cs.OL:
        sample=next(r for r in cs.members() if r['panel']=='extra')
        assert cv2.imread(str(cs.ROOT/sample['image']),cv2.IMREAD_GRAYSCALE).ndim==2
    if not (base/'5/trained.json').exists():
        cs.run(kind,ds)
        return
    # Resume only from hash-verified trained states, one panel at a time.
    protocol=cs.load(base/'protocol.json')
    assert protocol['manifest']==cs.sha(cs.D/'manifest.json')
    assert protocol['plan']==cs.sha(cs.BUDGET/'plan.json')
    assert protocol['version']==cs.__version__ and protocol['seed']==cs.PLAN[ds]['seed']
    det=cs.detector(kind)
    for k in (0,5):
        dest=base/str(k)
        prior=cs.load(dest/'trained.json')
        assert prior['protocol']==cs.sha(base/'protocol.json')
        assert prior['sha256']==cs.sha(dest/'selected.pt')
        det.load_state_dict(torch.load(dest/'selected.pt',weights_only=True,map_location='cpu'))
        cs.evaluate(cs.Data(),ds,k,kind,det,dest)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('kind',choices=['yolo','rtdetr'])
    ap.add_argument('dataset',choices=[cs.OL,cs.DO,cs.KO,cs.GS])
    a=ap.parse_args()
    execute(a.kind,a.dataset)
