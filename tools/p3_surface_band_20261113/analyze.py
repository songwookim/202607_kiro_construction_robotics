from pathlib import Path
import json
import numpy as np
from scipy.stats import binned_statistic_2d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('/home/irs/ros2_ws/scan_data/kiro_scan_3g');out=Path(__file__).parent
ref=json.loads((root/'20261113-195918_scan/hongik_estimate/estimate.json').read_text())
o=np.array(ref['ends']['S']['point_m']);u=np.array(ref['u']);w=np.array(ref['groove']['bevel_world']);n=np.array(ref['n_plate']);basis=np.c_[u,w,n]
xb=np.arange(-110,61,.5);ab=np.arange(-40,251,1.)
fig,axs=plt.subplots(1,3,figsize=(15,7),constrained_layout=True)
reports={}
for k,t in enumerate(['200612','201259']):
 d=np.load(root/('20261113-'+t+'_scan')/'scan.npz');p=d['points_world_m'];q=(p-o)@basis*1000
 # Reference axes orient only the diagnostic; broad un-welded strips estimate the present plate plane.
 mask=(q[:,0]>10)&(q[:,0]<185)&(((q[:,1]>-70)&(q[:,1]<-15))|((q[:,1]>20)&(q[:,1]<35)))&(abs(q[:,2]-10)<3)
 pts=q[mask][::5];A=np.c_[np.ones(len(pts)),pts[:,:2]];keep=np.ones(len(pts),bool)
 for _ in range(5):
  c=np.linalg.lstsq(A[keep],pts[keep,2],rcond=None)[0];r=pts[:,2]-A@c;scale=1.4826*np.median(abs(r[keep]-np.median(r[keep])));keep=abs(r)<max(3*scale,.3)
 h=q[:,2]-(c[0]+q[:,0]*c[1]+q[:,1]*c[2]);m=(q[:,0]>-40)&(q[:,0]<250)&(q[:,1]>-110)&(q[:,1]<60)&(abs(h)<30)
 grid=binned_statistic_2d(q[m,1],q[m,0],h[m],statistic='median',bins=[xb,ab]).statistic
 im=axs[k].imshow(grid.T,origin='lower',extent=[xb[0],xb[-1],ab[0],ab[-1]],vmin=-3,vmax=3,cmap='coolwarm',aspect='equal')
 axs[k].set_title(('Before P2' if k==0 else 'After P2 / P3 scan')+' '+t);axs[k].set_xlabel('Across seam (mm)');axs[k].set_ylabel('Along seam (mm)');axs[k].axhline(0,color='k',ls=':',lw=.6);axs[k].axhline(200,color='k',ls=':',lw=.6)
 centres=(xb[:-1]+xb[1:])/2;amid=(ab[:-1]+ab[1:])/2;section=np.nanmedian(grid[:,(amid>20)&(amid<180)],axis=1)
 axs[2].plot(centres,section,label=t)
 # Per 5-mm strip, extent of broad non-planar surface; empirical diagnostic only.
 bands=[]
 for alo in np.arange(15,180,5):
  section=np.nanmedian(grid[:,(amid>=alo)&(amid<alo+5)],axis=1)
  idx=np.where((centres>-10)&(centres<20)&(abs(section)>.6))[0]
  if len(idx):bands.append([float(alo),float(centres[idx[0]]),float(centres[idx[-1]])])
 reports[t]={'plane_residual_rms_mm':float(np.sqrt(np.mean(r[keep]**2))),'nonplanar_strips':bands,'plane_coefficients':c.tolist()}
fig.colorbar(im,ax=axs[:2],label='Height relative to surrounding plate (mm)',shrink=.65)
axs[2].set_xlim(-20,30);axs[2].set_ylim(-12,5);axs[2].grid();axs[2].legend();axs[2].set_xlabel('Across seam (mm)');axs[2].set_ylabel('Median height deviation (mm)');axs[2].set_title('Middle 160 mm: surface section')
fig.savefig(out/'surface_band.png',dpi=160)
(out/'diagnostic.json').write_text(json.dumps(reports,indent=2))
for t,d in reports.items():
 v=np.array(d['nonplanar_strips']);print(t,'plane RMS',d['plane_residual_rms_mm'],'strips',len(v),'edge median',np.median(v[:,1:],axis=0).tolist() if len(v) else None)
