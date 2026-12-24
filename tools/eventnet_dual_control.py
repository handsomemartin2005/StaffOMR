"""Parameter-matched control for task-specific routing, no new parameters.

Keep the pitch-side detection heatmap. Replace the two maps at the input of
MAHS and SEI by their arithmetic mean for *all* attribute decisions. The
shared attributes require one SEI invocation instead of two.
"""
import torch

from eventnet_dual import DualEventNet
from evaluate_eventnet_dual import run
from run_eventnet_dual import DEST, FILES, build as original_build, train
from staff_query_model import DIM, EventNet


class SharedReadout(DualEventNet):
    def forward(self, x, header_tokens, return_features=False, style=None,
                event_indices=None, native=None):
        heat, _, pitch, detail = super().forward(
            x, header_tokens, return_features=True, style=style, native=native)
        grid = (pitch + detail.rhythm) * .5
        if event_indices is not None:
            attrs, hidden = self.event_attributes(grid, event_indices, detail.native)
            return heat, attrs, hidden
        dense = dict(zip(DIM, self.attrs(grid).split(list(DIM.values()), 1)))
        return (heat, dense, grid, detail.native) if return_features else (heat, dense)

    event_attributes = EventNet.event_attributes


def build(arm, seed):
    if arm == "shared":
        torch.manual_seed(seed)
        return SharedReadout().cuda()
    return original_build(arm, seed)


if __name__ == "__main__":
    for long in [False, True]:
        train("shared", long, builder=build, files=(*FILES, "eventnet_dual_control"))
    run(("shared",), out=DEST / "control", builder=build)
