"""Matched component ablations for Divisi under the frozen OLiMPiC protocol."""
from pathlib import Path
import argparse, platform, torch
from torch import nn
from unittest.mock import patch
import acl_transfer as transfer
from acl_cohorts import D, O, OL, ROOT, load, save, sha
from eventnet_dual import DualEventNet
from eventnet_modern import ConvNeXtBlock, LayerNorm2d
from evaluate_eventnet_dual import run as eval_run
from eventnet_source_rest_fit import additions, augment, setup
from run_eventnet_dual import SEED, stage, verify

DEST = D / "eventnet_dual"
EVAL_OUT = DEST / "component_ablation" / "eval"

class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
    def forward(self, x):
        y = torch.nn.functional.silu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return torch.nn.functional.silu(x + y)

class ResStem(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.Sequential(nn.BatchNorm2d(16), nn.SiLU())
        self.stage1 = nn.Sequential(ResBlock(16), ResBlock(16))
        self.change = nn.Sequential(nn.Conv2d(16,24,1,bias=False), nn.BatchNorm2d(24), nn.SiLU())
        self.stage2 = nn.Sequential(ResBlock(24), ResBlock(24))
        self.down = nn.Sequential(nn.Conv2d(24,40,3,stride=2,padding=1,bias=False), nn.BatchNorm2d(40), nn.SiLU())
        self.stage3 = ResBlock(40)
    def forward(self,x):
        x=self.norm(x); x=self.stage1(x); x=self.change(x); x=self.stage2(x); x=self.down(x); return self.stage3(x)

class ModernAfterShared(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.Sequential(LayerNorm2d(16),nn.GELU())
        self.stage1=nn.Sequential(ConvNeXtBlock(16),ConvNeXtBlock(16))
        self.stage2_in=nn.Sequential(nn.Conv2d(16,24,1,bias=False),LayerNorm2d(24))
        self.stage2=nn.Sequential(ConvNeXtBlock(24),ConvNeXtBlock(24))
        self.down=nn.Sequential(nn.Conv2d(24,40,3,stride=2,padding=1,bias=False),LayerNorm2d(40),nn.GELU())
        self.stage3=ConvNeXtBlock(40)
    def forward(self,x):
        x=self.norm(x);x=self.stage1(x);x=self.stage2_in(x);x=self.stage2(x);x=self.down(x);return self.stage3(x)

class ComponentModel(DualEventNet):
    def __init__(self, name):
        super().__init__()
        self.component_name=name
        if name == "duration_convnext" or name == "duration_convnext_sr":
            self.visual.rhythm = ModernAfterShared()
        elif name == "duration_resnet" or name == "duration_resnet_sr":
            self.visual.rhythm = ResStem()
        elif name == "pitch_resnet" or name == "pitch_resnet_sr":
            self.visual.pitch = ResStem()
        elif name == "local_patch" or name == "local_patch_sr":
            self.local = nn.Sequential(nn.Conv2d(40,40,1,bias=False), nn.BatchNorm2d(40), nn.SiLU())
        elif name == "stem_patch" or name == "stem_patch_sr":
            self.visual.shared = nn.Sequential(nn.Conv2d(1,16,4,stride=2,padding=1,bias=False), nn.BatchNorm2d(16), nn.SiLU())
        else:
            raise ValueError(name)

def builder_for(name):
    def build(arm, seed):
        torch.manual_seed(seed)
        return ComponentModel(name).cuda()
    return build

def protocol(root, name):
    data = transfer.Data()
    proto = dict(arm=name, seed=SEED, dataset=OL, source_size=480, source_steps=1200,
                 shots=[5], batch=24, manifest=sha(D/"manifest.json"),
                 metric="Event-F1", encoder=sha(next((Path.home()/".cache/huggingface/hub/models--facebook--dinov2-small/snapshots").iterdir())/"model.safetensors"),
                 code={p.name: sha(p) for p in [Path(__file__), ROOT/"tools/acl_transfer.py", ROOT/"tools/staff_query_model.py", ROOT/"tools/eventnet_dual.py", ROOT/"tools/eventnet_modern.py"]},
                 precision=torch.get_float32_matmul_precision(), torch=str(torch.__version__),
                 python=platform.python_version(), device=torch.cuda.get_device_name())
    path=root/"protocol.json"; root.mkdir(parents=True,exist_ok=True)
    if path.exists():
        assert load(path)==proto
    else: save(path,proto)
    return proto

def train_one(name):
    torch.set_num_threads(2); torch.set_float32_matmul_precision("highest")
    root = DEST / "short" / name / OL / f"{SEED}_480" / name
    proto_root = DEST / "short" / name
    protocol(proto_root,name)
    data=transfer.Data(); fold=data.man["folds"][OL]
    build=builder_for(name)
    with patch.object(transfer,"build",build):
        source=stage(name,0)
        transfer.train(data,source,name,SEED,fold["train"]["480"],fold["val"],[OL],1200)
        ids=sum(data.man["supports"][OL][str(SEED)][:5],[])
        dest=stage(name,5)
        transfer.train(data,dest,name,SEED,ids,[],[OL],120,parent=source,mode="shot5")
    verify(source,name,fold["train"]["480"],1200)
    verify(dest,name,ids,120,source)
    print("TRAINED",name,flush=True)
    return build

def main():
    ap=argparse.ArgumentParser();ap.add_argument("names",nargs="*",default=["duration_convnext_sr","duration_resnet_sr","pitch_resnet_sr","local_patch_sr","stem_patch_sr"]); args=ap.parse_args()
    for name in args.names:
        build=train_one(name)
        eval_run(arms=(name,), jobs=[(0,False),(5,False)], out=EVAL_OUT/name, builder=build)
        print("EVALUATED",name,flush=True)

if __name__=="__main__": main()


