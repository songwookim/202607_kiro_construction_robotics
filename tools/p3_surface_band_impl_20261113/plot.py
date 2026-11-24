import sys,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,'/home/irs/ros2_ws/src/construct_robot_ros2/construct_robot')
from construct_robot.core.surface_band_estimate import _median_grid
root=Path('/home/irs/ros2_ws/scan_data/kiro_scan_3g/20261113-201259_scan')
e=json.loads((root/'hongik_estimate/estimate.json').read_text());g=e['groove']
o=np.array(e['ends']['S']['point_m']);u=np.array(e['u']);w=np.array(g['bevel_world']);n=np.array(e['n_plate']);basis=np.c_[u,w,n]
p=np.load(root/'scan.npz')['points_world_m'];q=(p-o)@basis*1000
z=_median_grid(q[:,0],q[:,1],q[:,2]-10,-10,-40,44,160)
fig,ax=plt.subplots(figsize=(7,9),constrained_layout=True)
im=ax.imshow(z,origin='lower',extent=[-40,40,-10,210],aspect='equal',cmap='coolwarm',vmin=-2,vmax=2)
v=(np.array(g['surface_band']['observed_centres_world_m'])-o)@basis*1000
keep=np.array(g['surface_band']['inlier_mask'])
ax.scatter(v[keep,1],v[keep,0],s=16,facecolor='none',edgecolor='k',label='Detected band centres')
ax.scatter(v[~keep,1],v[~keep,0],s=16,marker='x',color='grey',label='Excluded strip centres')
centre=(10*np.tan(np.deg2rad(30))-5)/2
ax.plot([centre]*2,[0,200],'k-',lw=1,label='Fitted cap centre line')
ax.axhline(0,color='green',ls='--');ax.axhline(200,color='green',ls='--',label='Plate ends after existing 200 mm normalization')
ax.set(xlabel='Across seam from virtual root corner (mm)',ylabel='Along seam (mm)',title='P3 surface-band fallback: scan 20:12:59')
ax.legend(loc='upper right',fontsize=7)
fig.colorbar(im,ax=ax,label='Height relative to flanking plate (mm)',shrink=.7)
fig.savefig(Path(__file__).with_name('detected_band.png'),dpi=160)
