"""Contextual effective-alter readout. The old note name and octave stay fixed."""
from pathlib import Path
import torch
from torch import nn
from staff_query_data import OUT

PATH=OUT/"pitch_audit"/"accidental.pt"


class AccidentalHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.key=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,80),nn.SiLU(),nn.Linear(80,15))
        self.glyph=nn.Sequential(nn.Conv2d(1,12,3,2,1),nn.SiLU(),nn.Conv2d(12,16,3,2,1),nn.SiLU(),
                                 nn.AdaptiveAvgPool2d((3,3)),nn.Flatten())
        self.local=nn.Sequential(nn.Linear(144+80+7+4,80),nn.SiLU(),nn.Linear(80,5))
        mapping=torch.zeros(15,7,5)
        for fifths in range(-7,8):
            for j,letter in enumerate("CDEFGAB"):
                a=int(letter in "FCGDAEB"[:max(0,fifths)])-int(letter in "BEADGCF"[:max(0,-fifths)])
                mapping[fifths+7,j,a+2]=1
        self.register_buffer("keymap",mapping)

    def forward(self,header,wide,hidden,geometry,letter):
        key=self.key(header.float())
        prior=(key.softmax(1)[:,None,:]@self.keymap[:,letter,:].transpose(0,1)).squeeze(1)
        # Local evidence can override the key signature for a written accidental.
        local=self.local(torch.cat([self.glyph(wide[:,None].float()/255),hidden.float(),
                             nn.functional.one_hot(letter,7).float(),geometry.float()],1))
        return (prior+.06).log()+local,key


class AccidentalReader:
    def __init__(self):
        ck=torch.load(PATH,map_location="cuda",weights_only=True)
        self.head=AccidentalHead().cuda().eval()
        self.head.load_state_dict(ck["weights"])
        self.cuts=ck["cuts"]

    def predict(self,d,idx,letter,domain,old):
        a,_=self.head(*[torch.as_tensor(d[k][idx],device="cuda") for k in ("header","wide","hidden","geometry")],letter)
        prob,pred=a.softmax(1).max(1)
        return torch.where(prob>=self.cuts[domain],pred,old)
