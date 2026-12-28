from tr_a import *
from dataA import *
import time
for panel in ['manifest','full']:
 for arm in ['TrOMR','TrOMR5']:
  path=D/(arm+'.pt')
  while not path.exists():time.sleep(5)
  time.sleep(2)
  net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
  infer(load(D/(panel+'.json')),D/'raw'/arm)
