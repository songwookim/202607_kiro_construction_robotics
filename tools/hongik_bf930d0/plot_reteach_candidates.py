from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('/home/irs/Downloads/hongik_run_bf930d0_20261106/rough_reteach');d=json.loads((R/'candidate_teach.json').read_text());meta=json.loads((R/'reconstruction.json').read_text());origin=np.array(meta['S']);axes=np.array(meta['axes']);Q=np.load(R/'cloud_0.npz')['local'];P=Q[np.isfinite(Q).all(axis=-1)];P=P[(P[:,2]>-25)&(P[:,2]<3)][::3];base=(origin+P@axes/1000)*1000
plane=np.array(d['top_plane_h_a_s_b_w_c']);depth=P[:,2]-(P[:,:2]@plane[:2]+plane[2]);old=np.array([d['old_teach_base_m']['S'],d['old_teach_base_m']['E']])*1000;new=np.array([d['inboard_candidates']['S']['base_mm'],d['inboard_candidates']['E']['base_mm']]);local=np.array([d['inboard_candidates']['S']['old_seam_local_mm'],d['inboard_candidates']['E']['old_seam_local_mm']]);edges=np.array([d['edge_candidates']['S']['base_mm'],d['edge_candidates']['E']['base_mm']])
fig,axs=plt.subplots(1,2,figsize=(11,6),constrained_layout=True)
a=axs[0];im=a.scatter(base[:,0],base[:,1],s=1,c=depth,cmap='viridis',vmin=-12,vmax=0,rasterized=True);a.plot(old[:,0],old[:,1],'r--',lw=2,label='Previous taught S-E');a.plot(edges[:,0],edges[:,1],color='#ff8c00',lw=1.5,label='Rough groove axis');a.plot(new[:,0],new[:,1],'-o',color='#e600b8',lw=2,ms=7,label='Selected new S/E (inboard)')
for label,p,ofs in [('S',new[0],(10,8)),('E',new[1],(10,-5))]:a.annotate('New '+label,p[:2],textcoords='offset points',xytext=ofs,color='#a60085',weight='bold',bbox={'fc':'white','alpha':.8,'ec':'none'})
for label,p in zip(['Old S','Old E'],old):a.annotate(label,p[:2],xytext=(5,4),textcoords='offset points',color='red',fontsize=8)
a.set(xlabel='robot_base_link X [mm]',ylabel='robot_base_link Y [mm]',title='Top view in robot base coordinates');a.set_aspect('equal',adjustable='datalim');a.legend(fontsize=8,loc='best')
a=axs[1];a.scatter(P[:,0],P[:,1],s=1,c=depth,cmap='viridis',vmin=-12,vmax=0,rasterized=True);a.plot([0,192.804],[0,0],'r--',lw=2,label='Previous taught seam');C=np.array(d['leg_fits'][0]['centers']);a.plot(C[:,0],C[:,1],color='orange',lw=1,label='Detected groove opening center');a.plot(local[:,0],local[:,1],'-o',color='#e600b8',lw=2,ms=7)
for label,p,ofs in [('S',local[0],(8,8)),('E',local[1],(8,4))]:a.annotate('New '+label,p[:2],xytext=ofs,textcoords='offset points',color='#a60085',weight='bold',bbox={'fc':'white','alpha':.8,'ec':'none'})
a.set(xlabel='Along previous seam s [mm]',ylabel='Across previous seam w [mm]',title='New groove rotated about 24.8 degrees');a.set_aspect('equal',adjustable='datalim');a.legend(fontsize=8,loc='best')
for ax in axs:ax.grid(alpha=.2)
fig.colorbar(im,ax=axs,label='Surface height relative to fitted plate top [mm]',shrink=.7,pad=.02)
fig.suptitle('Rough new teaching candidates from the saved scan | NOT applied to the robot',fontsize=12)
fig.savefig(R/'new_teach_candidates.png',dpi=160);fig.savefig(R/'new_teach_candidates.pdf')
