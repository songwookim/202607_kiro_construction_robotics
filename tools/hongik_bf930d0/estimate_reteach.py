"""Rough, offline-only groove and endpoint proposals. Does not modify teaching."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import binned_statistic_2d
from scipy.ndimage import map_coordinates
R=Path('/home/irs/Downloads/hongik_run_bf930d0_20261106/rough_reteach');meta=json.loads((R/'reconstruction.json').read_text());axes=np.array(meta['axes']);S=np.array(meta['S']);rng=np.random.default_rng(14)
sedges=np.arange(-45,240,.75);wedges=np.arange(-100,111,.75);ss=(sedges[:-1]+sedges[1:])/2;ww=(wedges[:-1]+wedges[1:])/2;SG,WG=np.meshgrid(ss,ww,indexing='ij');legs=[];allcenters=[]
for leg in range(2):
 q=np.load(R/f'cloud_{leg}.npz')['local'];v=q[np.isfinite(q).all(axis=-1)]
 h=binned_statistic_2d(v[:,0],v[:,1],v[:,2],statistic='median',bins=[sedges,wedges]).statistic
 mask=np.isfinite(h)&(h>-10)&(h<2)
 for _ in range(6):
  A=np.column_stack([SG[mask],WG[mask],np.ones(mask.sum())]);coef=np.linalg.lstsq(A,h[mask],rcond=None)[0];D=h-(coef[0]*SG+coef[1]*WG+coef[2]);mask=np.isfinite(h)&(np.abs(D)<.7)
 cand=np.isfinite(D)&(D < -3)&(D > -16)
 X=np.column_stack([SG[cand],WG[cand]]);best=None
 for _ in range(1200):
  pair=X[rng.choice(len(X),2,replace=False)];delta=pair[1]-pair[0]
  if abs(delta[0])<60:continue
  a=delta[1]/delta[0]
  if abs(a)>1.5:continue
  b=pair[0,1]-a*pair[0,0];dist=np.abs(X[:,1]-a*X[:,0]-b)/np.sqrt(1+a*a);good=dist<4.5;score=good.sum()
  if best is None or score>best[0]:best=(score,a,b)
 _,a,b=best;centers=[]
 for i,s in enumerate(ss):
  pred=a*s+b;f=D[i];sel=(abs(ww-pred)<17)&np.isfinite(f)
  ids=np.flatnonzero(sel)
  if len(ids)<25:continue
  # Interpolate small missing gaps in the groove before locating opening boundaries.
  wi=ww[ids];z=f[ids];grid=ww[(ww>=wi.min())&(ww<=wi.max())];di=np.interp(grid,wi,z)
  low=di < -1.5
  changes=np.diff(np.r_[False,low,False].astype(int));starts=np.flatnonzero(changes==1);stops=np.flatnonzero(changes==-1)
  choices=[]
  for lo,hi in zip(starts,stops):
   if lo<3 or hi>len(grid)-3:continue
   width=grid[hi]-grid[lo];center=(grid[lo]+grid[hi])/2
   if 4<width<22 and np.nanmin(di[lo:hi]) < -5 and abs(center-pred)<10:
    if np.median(di[lo-3:lo])>-1.5 and np.median(di[hi:hi+3])>-1.5:choices.append((abs(center-pred),center,width))
  if choices:
   _,w,width=min(choices);centers.append([s,w,width])
 centers=np.array(centers)
 for _ in range(4):
  ac,bc=np.polyfit(centers[:,0],centers[:,1],1);resid=centers[:,1]-ac*centers[:,0]-bc;centers=centers[abs(resid)<max(.7,3*np.median(abs(resid-np.median(resid))))]
 print('leg',leg,'plane',coef,'groove',ac,bc,'centers',len(centers),'span',centers[[0,-1]],flush=True)
 allcenters.append(centers);np.savez_compressed(R/f'grid_{leg}.npz',H=h,D=D,s=ss,w=ww,centers=centers,plane=coef)
 legs.append({'leg':leg,'plane':coef.tolist(),'line_w_from_s':[float(ac),float(bc)],'centers':centers.tolist()})
C=np.concatenate(allcenters);a,b=np.polyfit(C[:,0],C[:,1],1);direction=np.array([1.,a]);direction/=np.linalg.norm(direction);perp=np.array([-direction[1],direction[0]]);origin=np.array([0.,b]);t=np.arange(-70,260,.5)
# Estimate physical ends using plate-top occupancy in two bands flanking the groove.
profiles=[]
for leg in range(2):
 z=np.load(R/f'grid_{leg}.npz');D=z['D'];H=z['H'];occupied=(np.isfinite(D)&(abs(D)<1.2)).astype(float)
 bandstats=[]
 for side in [-1,1]:
  offsets=np.arange(12,29,1)*side;P=origin+t[:,None,None]*direction+offsets[None,:,None]*perp
  ij=np.array([(P[:,:,0]-ss[0])/.75,(P[:,:,1]-ww[0])/.75]);inside=(ij[0]>=0)&(ij[0]<=len(ss)-1)&(ij[1]>=0)&(ij[1]<=len(ww)-1)
  occ=map_coordinates(occupied,ij,order=1,mode='constant',cval=np.nan);coverage=np.mean(inside,axis=1);count=np.sum(np.isfinite(occ),axis=1);frac=np.divide(np.nansum(occ,axis=1),count,out=np.full(count.shape,np.nan,dtype=float),where=count>0);frac[coverage<.9]=np.nan
  # First and last central connected occupied run; keep physical endpoint ambiguous when scan coverage ends first.
  on=np.isfinite(frac)&(frac>.65);runs=np.flatnonzero(np.diff(np.r_[False,on,False].astype(int)));pairs=list(zip(runs[::2],runs[1::2]));lo,hi=max(pairs,key=lambda p:p[1]-p[0]);bandstats.append({'side':side,'t_start_mm':float(t[lo]),'t_end_mm':float(t[hi-1]),'coverage_start':float(coverage[lo]),'coverage_end':float(coverage[hi-1]),'fraction':frac.tolist()})
 profiles.append(bandstats)
 print('leg',leg,'plate band extents',[(x['side'],x['t_start_mm'],x['t_end_mm']) for x in bandstats],flush=True)
# Match the two plate bands and two scan directions. Use midpoint boundary estimate for rough teaching.
tstart=float(np.median([x['t_start_mm'] for l in profiles for x in l]));tend=float(np.median([x['t_end_mm'] for l in profiles for x in l]));plane=np.mean([l['plane'] for l in legs],axis=0)
def proposal(tv):
 sw=origin+tv*direction;h=plane@np.r_[sw,1.];local=np.r_[sw,h];base=S+local@axes/1000
 return {'base_m':base.tolist(),'base_mm':(base*1000).tolist(),'old_seam_local_mm':local.tolist()}
# Also provide inboard alternatives for a limited-confidence physical-end estimate.
out={'kind':'rough_reteach_candidates_not_applied','frame_id':'robot_base_link','units':'m','method':'dominant plate plane + depressed groove opening center + two flanking plate-top bands','calibration':'nominal; absolute optical alignment not validated','old_teach_base_m':{'S':meta['S'],'E':meta['E']},'groove_line_w_a_s_plus_b_mm':[float(a),float(b)],'rotation_from_old_seam_deg':float(np.degrees(np.arctan(a))),'top_plane_h_a_s_b_w_c':plane.tolist(),'plate_band_boundaries':[[{k:v for k,v in x.items() if k!='fraction'} for x in leg] for leg in profiles],'boundary_t_mm':{'S':tstart,'E':tend},'edge_candidates':{'S':proposal(tstart),'E':proposal(tend)},'inboard_candidates':{'S':proposal(tstart+8),'E':proposal(tend-8)},'estimated_edge_length_mm':tend-tstart,'inboard_length_mm':tend-tstart-16,'groove_opening_width_median_mm':float(np.median(C[:,2])),'leg_fits':legs}
(R/'candidate_teach.json').write_text(json.dumps(out,indent=2,allow_nan=False));np.savez(R/'boundary_profiles.npz',t=t,profiles=np.array([[x['fraction'] for x in l] for l in profiles]));print(json.dumps({k:out[k] for k in ['rotation_from_old_seam_deg','edge_candidates','inboard_candidates','estimated_edge_length_mm']},indent=2),flush=True)
