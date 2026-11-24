from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binned_statistic_2d
R=Path('/home/irs/Downloads/hongik_run_bf930d0_20261106/rough_reteach')
a=np.load(R/'cloud_0.npz');Q=a['local'];v=Q[np.isfinite(Q).all(axis=-1)];edges=[np.arange(-45,240,1),np.arange(-100,111,1)]
H=binned_statistic_2d(v[:,0],v[:,1],v[:,2],statistic='median',bins=edges).statistic
fig,axs=plt.subplots(1,3,figsize=(17,6),constrained_layout=True)
im=axs[0].pcolormesh(edges[0],edges[1],H.T,shading='auto',vmin=-30,vmax=0,cmap='viridis');fig.colorbar(im,ax=axs[0],label='Height from old plane [mm]');axs[0].set(xlabel='s along old seam [mm]',ylabel='w across old seam [mm]');axs[0].plot([0,192.804],[0,0],'r-',lw=2)
for s in [-20,0,30,70,110,150,190,220]:
 sel=np.abs(Q[:,:,0].mean(axis=1)-s).argmin();P=Q[sel];axs[1].plot(P[:,1],P[:,2],lw=.8,label=str(s));
axs[1].set(xlabel='w [mm]',ylabel='height [mm]',ylim=(-40,5));axs[1].legend(title='s position')
for w in [-60,-30,-10,0,10,30,60]:
 j=np.argmin(np.abs((edges[1][:-1]+.5)-w));axs[2].plot(edges[0][:-1]+.5,H[:,j],label=str(w))
axs[2].set(xlabel='s [mm]',ylabel='height [mm]',ylim=(-40,5));axs[2].legend(title='w position')
for ax in axs:ax.grid(alpha=.2)
fig.savefig(R/'preview.png',dpi=140);np.savez(R/'height_grid.npz',H=H,s=edges[0][:-1]+.5,w=edges[1][:-1]+.5)
