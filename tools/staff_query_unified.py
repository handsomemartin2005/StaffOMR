"""Single-checkpoint inference for the style-conditioned Staff Query model."""
import cv2
import torch

from staff_query_data import OUT, ROOT, strips
from staff_query_model import EventNet, Headers, predict_strip


ALL_MODULES = dict(phase_film=True, anisotropic=True, causal_scan=True,
                   sparse_events=True, pitch_grammar=True, style_film=True)


class UnifiedTranscriber:
    def __init__(self,checkpoint=None):
        torch.set_num_threads(2)
        self.header=Headers()
        self.model=EventNet(**ALL_MODULES).cuda().eval()
        path=checkpoint or OUT/"all_modules/best.pt"
        saved=torch.load(path,map_location="cuda",weights_only=True)
        self.model.load_state_dict(saved["model"])
        self.threshold=float(saved["threshold"])

    @torch.inference_mode()
    def predict(self,image):
        gray=cv2.imread(str(image),cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(image)
        sections=strips(image,normalize_paper=True,track_lines=False,with_warp=True)
        if not sections:
            return []
        memory,style=self.header.encode([section[0] for section in sections])
        events=[]
        for index,(strip,geometry) in enumerate(sections):
            candidates=predict_strip(self.model,strip,memory[index:index+1],
                                     style=style[index:index+1],native_image=strip)
            left,middle,scale,_=geometry
            for confidence,pitch,duration,x,y,row in candidates:
                if confidence<self.threshold:
                    continue
                events.append(dict(staff=index+1,x=x,y=y,source_x=x/scale+left,
                                   source_y=(y-64)/scale+middle,pitch=pitch,
                                   duration=str(duration),confidence=confidence,
                                   attributes=row))
        return events
