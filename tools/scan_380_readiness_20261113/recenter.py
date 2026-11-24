from pathlib import Path
import json,time
import numpy as np
from test_groove_estimate_model import _scan,SPEC
from construct_robot.core.groove_estimate import estimate_groove_model,estimate_groove_outline,fit_ends_to_length
rows=[]
P,fi,O,truth,T=_scan(centre_x=67,standoff_m=.5,length_mm=380)
g=estimate_groove_model(P,fi,O,spec=SPEC,up=(0,1,0),optical_frames=T)
ref=dict(g['bevel_plate_edge'],bevel_world=g['bevel_world'],root_gap_mm=g['root_gap_mm'])
for kind in ('model','outline'):
 for angle,shift in ((8.,(30.,-12.)),(-8.,(-25.,15.)),(3.,(-10.,8.)),(-3.,(-10.,8.))):
  centre=shift[0]+190*np.sin(np.radians(angle))+(15 if kind=='model' else 67)
  P,fi,O,truth,T=_scan(angle,shift,fill_depth=None if kind=='model' else .2,centre_x=centre,standoff_m=.45 if kind=='model' else .5,length_mm=380)
  row=dict(kind=kind,angle=angle,centre_x=centre);t=time.perf_counter()
  try:
   if kind=='model':g=estimate_groove_model(P,fi,O,spec=SPEC,up=(0,1,0),optical_frames=T)
   else:g=estimate_groove_outline(P,fi,O,reference=ref,optical_frames=T,spec=SPEC,up=(0,1,0))
   f=fit_ends_to_length(g,380);B=np.c_[truth['u'],truth['w'],(0,1,0)]
   row.update(raw_length=g['length_mm'],errors={e:((f['corner1_'+e]-truth[e])@B*1000).tolist() for e in ('S','E')})
  except Exception as e:row['error']=str(e)
  row['seconds']=time.perf_counter()-t;rows.append(row);print(row,flush=True)
open(Path(__file__).with_name('recenter.json'), 'w').write(json.dumps(rows,indent=2))
