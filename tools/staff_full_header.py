"""Dynamic native-resolution staff headers and ordered key-signature decoding."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from staff_query_data import OUT
from staff_query_model import header

DEST=OUT/"full_header"
# Signed line/space offsets above the bottom line in standard G2 notation.
TREBLE={1:[8,5,9,6,3,7,4],-1:[4,7,3,6,2,5,1]}
BASS={1:[6,3,7,4,1,5,2],-1:[2,5,1,4,0,3,-1]}


def boundary(im):
    # Use the first confident bar stroke after the opening music glyph cluster.
    band=im[48:81]
    cols=(band>max(16,np.percentile(band,80)*.32)).mean(0)
    marks=np.flatnonzero(cols>.87)
    groups=np.split(marks,np.flatnonzero(np.diff(marks)>1)+1)
    # A bar at the beginning of the system can follow a substantial blank indent.
    glyph=im[31:95].copy()
    for y in (48,56,64,72,80):
        glyph[y-32:y-28]=0
    occupied=(glyph>45).sum(0)>=3
    candidates=[int(group[0]) for group in groups if len(group) and occupied[:group[0]].sum()>=36]
    # A brace, opening bar, or stem in a clef can satisfy the vertical-stroke test.
    # Keep one additional separated stroke group as context before closing the crop.
    if candidates:
        first=candidates[0]
        following=next((x for x in candidates[1:] if x-first>=24),None)
        if following is not None:
            return min(im.shape[1],following+5)
    hits=np.flatnonzero(occupied)
    if not len(hits):return im.shape[1]
    # When bar evidence is faint, retain the first separated opening cluster
    # plus the next cluster. Fall back to the full strip if there is no gap.
    gaps=hits[:-1][(np.diff(hits)>15)&(np.cumsum(np.ones(len(hits)-1))>=36)]
    return min(im.shape[1],int(gaps[min(2,len(gaps)-1)])+10) if len(gaps) else im.shape[1]


def native_crop(ink,im,g):
    end=boundary(im)
    left,mid,scale,warp=g
    # Resample from native pixels, rectifying the staff without first shrinking the image.
    nx=max(1,round(end/scale)); ny=max(1,round(96/scale))
    xx=np.arange(nx,dtype=np.float32)[None,:]+float(left)
    offs=0 if warp is None else np.interp(np.arange(nx)*scale,np.arange(len(warp)),warp)[None,:]/scale
    yy=(np.arange(ny,dtype=np.float32)[:,None]+float(mid)-48/scale+offs)
    crop=cv2.remap(ink,np.broadcast_to(xx,(ny,nx)).astype('f'),np.broadcast_to(yy,(ny,nx)).astype('f'),cv2.INTER_LINEAR)
    return crop,end


def fit_canvas(im,h,w):
    s=min(w/im.shape[1],h/im.shape[0])
    rw=max(1,round(im.shape[1]*s));rh=max(1,round(im.shape[0]*s))
    resized=cv2.resize(im,(rw,rh),interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_LINEAR)
    canvas=np.zeros((h,w),np.uint8)
    y=(h-rh)//2
    canvas[y:y+rh,:rw]=resized
    return canvas,rw


class KeyNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for a,b in [(1,16),(16,32),(32,48)]:
            layers.extend([nn.Conv2d(a,b,3,2,1),nn.GroupNorm(4,b),nn.SiLU()])
        self.visual=nn.Sequential(*layers)
        self.seq=nn.GRU(48*6,48,bidirectional=True,batch_first=True)
        self.sign=nn.Linear(96,3)
        self.count=nn.Linear(96,8)
        self.clef=nn.Linear(96,9)
        self.pos=nn.Linear(96,7*16)
        self.attn=nn.Linear(96,7)

    def forward(self,x,width):
        z=self.visual(x[:,None].float()/255)
        z=F.adaptive_avg_pool2d(z,(6,z.shape[3])).permute(0,3,1,2).flatten(2)
        z,_=self.seq(z)
        valid=torch.arange(z.shape[1],device=z.device)[None,:] < ((width[:,None]+7)//8)
        pooled=(z*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True)
        att=self.attn(z).masked_fill(~valid[:,:,None],-1e4).softmax(1)
        slots=torch.einsum("btk,btd->bkd",att,z)
        pos=self.pos.weight.view(7,16,96)
        y=torch.einsum("bkd,kyd->bky",slots,pos)+self.pos.bias.view(7,16)
        return self.sign(pooled),self.count(pooled),self.clef(pooled),y,att


def keylog(probs):
    sign,count=probs[:2]
    vals=torch.arange(-7,8,device=sign.device)
    return sign.log_softmax(1)[:,vals.sign()+1]+count.log_softmax(1)[:,vals.abs()]
