from pathlib import Path
import json,time
import numpy as np
from test_groove_estimate_model import _scan,SPEC
from construct_robot.core.groove_estimate import estimate_groove_model,estimate_groove_outline
rows=[]
P,fi,O,_,T=_scan(centre_x=67,standoff_m=.435,length_mm=380)
bare=estimate_groove_model(P,fi,O,spec=SPEC,up=(0,1,0),optical_frames=T)
edge=bare['bevel_plate_edge'];print('bare outer',edge,flush=True)
ref=dict(edge,bevel_world=bare['bevel_world'],root_gap_mm=bare['root_gap_mm']) if edge else None
for angle in (0.,3.,-3.):
 for centred in (False,True):
  x=67+190*np.sin(np.radians(angle)) if centred else 67
  P,fi,O,_,T=_scan(angle,fill_depth=.2,centre_x=x,standoff_m=.435,length_mm=380)
  row=dict(angle=angle,centred=centred,standoff_m=.435,centre_x=x)
  try:
   g=estimate_groove_outline(P,fi,O,reference=ref,optical_frames=T,spec=SPEC,up=(0,1,0))
   row.update(raw_length=g['length_mm'],coverage=g['outer_edge_coverage'])
  except Exception as e:row['error']=str(e)
  rows.append(row);print(row,flush=True)
open(Path(__file__).with_name('current_view.json'), 'w').write(json.dumps(rows,indent=2))
