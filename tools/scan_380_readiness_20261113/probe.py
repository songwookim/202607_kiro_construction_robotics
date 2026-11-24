from pathlib import Path
import json,time
import numpy as np
from test_groove_estimate_model import _scan,SPEC
from construct_robot.core.groove_estimate import estimate_groove_model,estimate_groove_outline,fit_ends_to_length,check_scan_covers_ends
from construct_robot.application.kiro_estimate import specimen_length_for
rows=[]
for L in (200.,380.):
 for angle,shift in ((0.,(0.,0.)),(8.,(30.,-12.)),(-8.,(-25.,15.))):
  for fill in (None,5.):
   P,fi,O,truth,T=_scan(angle,shift,fill,length_mm=L)
   P=P+np.random.default_rng(10).normal(0,0.03e-3,P.shape)
   t=time.perf_counter();row=dict(length=L,angle=angle,shift=shift,fill=fill,points=len(P))
   try:
    g=estimate_groove_model(P,fi,O,spec=SPEC,up=(0,1,0),optical_frames=T)
    selected=specimen_length_for(g['length_mm'],SPEC);f=fit_ends_to_length(g,selected)
    B=np.c_[truth['u'],truth['w'],(0,1,0)]
    row.update(raw_length=g['length_mm'],selected=selected,gap=g['root_gap_mm'],errors={e:((f['corner1_'+e]-truth[e])@B*1000).tolist() for e in ('S','E')},outer=g['bevel_plate_edge'])
   except Exception as e:row.update(error=str(e))
   row['seconds']=time.perf_counter()-t;rows.append(row);print(json.dumps(row),flush=True)
# A fully filled 380 mm specimen located from its own bare reference.
P,fi,O,truth,T=_scan(centre_x=67,standoff_m=.5,length_mm=380)
g=estimate_groove_model(P,fi,O,spec=SPEC,up=(0,1,0),optical_frames=T)
ref=dict(g['bevel_plate_edge'],bevel_world=g['bevel_world'],root_gap_mm=g['root_gap_mm'])
for angle in (0.,3.,-3.,8.,-8.):
 P,fi,O,truth,T=_scan(angle,(-10,8),fill_depth=.2,centre_x=67,standoff_m=.5,length_mm=380)
 t=time.perf_counter();row=dict(case='filled_outline',angle=angle,length=380)
 try:
  g=estimate_groove_outline(P,fi,O,reference=ref,optical_frames=T,spec=SPEC,up=(0,1,0))
  f=fit_ends_to_length(g,380);B=np.c_[truth['u'],truth['w'],(0,1,0)]
  row.update(raw_length=g['length_mm'],errors={e:((f['corner1_'+e]-truth[e])@B*1000).tolist() for e in ('S','E')})
 except Exception as e:row['error']=str(e)
 row['seconds']=time.perf_counter()-t;rows.append(row);print(json.dumps(row),flush=True)
open(Path(__file__).with_name('results.json'), 'w').write(json.dumps(rows,indent=2))
