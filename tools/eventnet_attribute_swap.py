"""OLiMPiC-only diagnostic. Keep detection on ConvNeXt; swap the attribute maps.

Identical parameters, initialization, candidate source, SEI invocation count
and shared tensors to DualEventNet. No added head, loss, gate or data.
"""
from pathlib import Path
import torch

from acl_cohorts import load, save, sha
from eventnet_dual import DualEventNet, DetailFeatures, DURATION
from staff_query_model import EventNet
from run_eventnet_dual import DEST, FILES, SEED, build as original, train

NAME = "swap"


class SwappedAttributes(DualEventNet):
    def forward(self, x, header_tokens, return_features=False, style=None,
                event_indices=None, native=None):
        heat, dense, grid, raw = EventNet.forward(
            self, x, torch.cat((header_tokens, header_tokens), dim=0),
            return_features=True, style=style, native=native)
        modern, cnn = grid.chunk(2)
        detail = DetailFeatures(raw, modern)
        if event_indices is not None:
            attrs, features = self.event_attributes(cnn, event_indices, detail)
            return heat[:len(x)], attrs, features
        attrs = {name: value.chunk(2)[int(name not in DURATION)] for name, value in dense.items()}
        output = (heat[:len(x)], attrs)
        return (*output, cnn, detail) if return_features else output


def build(arm, seed):
    if arm != NAME:
        return original(arm, seed)
    torch.manual_seed(seed)
    return SwappedAttributes().cuda()


def check():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    ref = DualEventNet().eval()
    torch.manual_seed(SEED)
    model = SwappedAttributes().eval()
    torch.testing.assert_close(model.state_dict(), ref.state_dict(), rtol=0, atol=0)
    assert sum(p.numel() for p in model.parameters()) == 393050
    x, h = torch.rand(2,1,128,256), torch.rand(2,8,384)
    ids = torch.tensor([[1, 5, 11], [0, 31, 12], [0, 0, 0], [1, 7, 3]])
    with torch.no_grad():
        heat, _, modern, side = ref(x,h,True,native=x)
        other, dense, cnn, aux = model(x,h,True,native=x)
        torch.testing.assert_close(heat, other)
        torch.testing.assert_close(cnn, side.rhythm)
        torch.testing.assert_close(modern, aux.rhythm)
        torch.testing.assert_close(side.native, aux.native)
        a, _ = EventNet.event_attributes(model, modern, ids, aux.native)
        b, _ = EventNet.event_attributes(model, cnn, ids, aux.native)
        _, r, _ = model(x,h,native=x,event_indices=ids)
        for k,v in r.items():
            torch.testing.assert_close(v, (a if k in DURATION else b)[k])
    heat, heads, _ = model(x,h,native=x,event_indices=ids)
    pair = (model.visual.pitch.downsample[0].weight, model.visual.rhythm[-1][0].weight)
    for i, loss in enumerate([heat.sum(), heads["pitch"].square().sum(),
                              sum(heads[k].square().sum() for k in sorted(DURATION))]):
        a,b = torch.autograd.grad(loss,pair,retain_graph=i<2)
        assert (a.abs().sum().item()>0, b.abs().sum().item()>0) == (i!=1, i==1)
    print("Swap check passed. Detector = modern, pitch/rest = CNN, duration = modern.", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    check()
    if not args.check:
        for long in (False, True):
            train(NAME, long, builder=build, files=(*FILES,"eventnet_attribute_swap"))
