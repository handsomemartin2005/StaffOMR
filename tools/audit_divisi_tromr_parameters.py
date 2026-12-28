"""Check parameter counts and tensor shapes against the actual TrOMR checkpoints."""
import os,sys,json,hashlib
from pathlib import Path
import torch
R=Path(__file__).resolve().parents[1]
O=R/'outputs'
upstream=O/'acl_smt_tromr_01a2b129'
source=upstream/'official/tromr'
sys.path[:0]=[str(upstream/'deps'),str(source)]
os.chdir(source)
from configs import getconfig
from model import TrOMR
torch.set_num_threads(2)
config=getconfig(str(source/'workspace/config.yaml'))
net=TrOMR(config)
net.decoder.note_mask.requires_grad_(False)
n=sum(p.numel() for p in net.parameters() if p.requires_grad)
records={}
for ds in ['OLiMPiC','DoReMi','Kozeluh','GrandStaff-LMX']:
    base=O/('acl_groupA_01a2b129' if ds=='OLiMPiC' else 'divisi_external_'+ds)
    for k in (0,5):
        p=base/('TrOMR5.pt' if k else 'TrOMR.pt')
        net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True),strict=True)
        records[f'{ds}/{k}']=dict(trainable=n,checkpoint=hashlib.sha256(p.read_bytes()).hexdigest())
print(n,len(records))
(O/'divisi_final_audit/tromr_parameters.json').write_text(json.dumps(records,indent=2),encoding='utf8')
