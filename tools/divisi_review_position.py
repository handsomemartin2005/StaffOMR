"""Train a heatmap-loss ablation with all attribute and position-aligned labels kept."""
from pathlib import Path
from unittest.mock import patch
import divisi_review_train as review
import divisi_same_encoder as hom
from divisi_same_encoder import transfer,SEED
from staff_query_model import loss_for
arm="no_position"
review.ARMS=review.ARMS+(arm,)
review.ENCODERS[arm]=review.Headers
original=transfer.loss_for
def no_heat(model,batch):
 return original(model,batch,supervise_heat=False)
def main():
 with patch.multiple(hom,OUT=review.BASE,ARMS=(arm,),build=review.build),      patch.object(transfer,"Headers",review.Headers),patch.object(transfer,"loss_for",no_heat):
  hom.train()
if __name__=="__main__":main()
