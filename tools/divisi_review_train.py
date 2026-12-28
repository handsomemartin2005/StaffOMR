"""One source fit + mixed five-page replay for each isolated control."""
import sys
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
import numpy as np
import divisi_same_encoder as hom
from divisi_same_encoder import rp, ref, transfer, SEED, load, save, sha, ROOT
from staff_query_model import Headers, header
from eventnet_dual import DualEventNet

BASE=ref.DEST/"review_controls"
ARMS=("no_attention","no_header","random_dino","cnn_header")


class IndependentEvents(nn.Module):
    def __init__(self,old):
        super().__init__()
        self.input=old.input
        self.norm1,self.norm2,self.ffn=old.norm1,old.norm2,old.ffn

    def forward(self,features,indices,batches,**kwargs):
        x=self.input(features)
        for n1,n2,ff in zip(self.norm1,self.norm2,self.ffn):
            x=n1(x)
            x=n2(x+ff(x))
        return x


class RandomHeaders(Headers):
    def __init__(self):
        from transformers import AutoConfig,AutoModel
        path=next((Path.home()/".cache/huggingface/hub/models--facebook--dinov2-small/snapshots").iterdir())
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(SEED)
            self.net=AutoModel.from_config(AutoConfig.from_pretrained(path,local_files_only=True)).eval().requires_grad_(False).cuda()


class NoHeaders:
    def __call__(self,images):
        return torch.zeros(len(images),8,384,device="cuda")


class RawHeaders:
    def __call__(self,images):
        return torch.as_tensor(np.stack([header(im) for im in images]),device="cuda")[:,None].float()/255


class LearnedHeaders(DualEventNet):
    def __init__(self):
        super().__init__()
        self.reader=nn.Sequential(nn.Conv2d(1,16,5,2,2),nn.SiLU(),nn.Conv2d(16,32,3,2,1),nn.SiLU(),
            nn.Conv2d(32,48,3,2,1),nn.SiLU(),nn.AdaptiveAvgPool2d((2,4)),nn.Conv2d(48,384,1))

    def forward(self,x,header_tokens,*args,**kwargs):
        h=self.reader(header_tokens.reshape(-1,1,128,160)).flatten(2).transpose(1,2)
        return super().forward(x,h,*args,**kwargs)


class FlatRawHeaders(RawHeaders):
    def __call__(self,images):
        return super().__call__(images).reshape(len(images),128,160)


ENCODERS=dict(no_attention=Headers,no_header=NoHeaders,random_dino=RandomHeaders,cnn_header=FlatRawHeaders)


def build(arm,seed=SEED):
    assert arm in ARMS and seed==SEED
    torch.manual_seed(seed)
    model=LearnedHeaders() if arm=="cnn_header" else DualEventNet()
    if arm=="no_attention":
        model.event_interaction=IndependentEvents(model.event_interaction)
    return model.cuda()


def train(arm):
    root=BASE/arm
    spec=dict(driver=sha(Path(__file__)),wrapped=sha(Path(hom.__file__)),arm=arm,seed=SEED,
              input_features=ENCODERS[arm].__name__,recipe="joint rest labels; single final checkpoint; 1200+120 updates")
    lock=root/"review_config.json"
    if not lock.exists():
        save(lock,spec)
    assert load(lock)==spec
    with patch.multiple(hom,OUT=root,ARMS=(arm,),build=build),patch.object(transfer,"Headers",ENCODERS[arm]):
        hom.train()
    print("TRAINED",arm,flush=True)


if __name__=="__main__":
    for name in sys.argv[1:] or ARMS:
        train(name)
