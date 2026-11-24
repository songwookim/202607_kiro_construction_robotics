"""Standalone plot from saved geometry JSON; no ROS dependency."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('/home/irs/Downloads/hongik_run_bf930d0_20261106');d=json.loads((R/'scan_geometry_plot_data.json').read_text());g=json.loads((R/'scan_geometry.json').read_text())
fig,axs=plt.subplots(1,3,figsize=(17,6),constrained_layout=True)
colors={'bf_approach':'#ea8c21','bf_descend':'#9b59b6','leg1_S_to_E':'#2364cc','leg2_E_to_S':'#24a898','bf_retreat':'#666666'}
a=axs[0];teach=np.array(d['teach_base_mm']);a.plot(teach[:,0],teach[:,1],'ro-',lw=3,label='Old taught S-E (laser hits)')
for label,P in [('S',teach[0]),('E',teach[1])]:a.annotate(label,P[:2],xytext=(5,5),textcoords='offset points')
for m in d['moves']:
 P=np.array(m['torch_base_mm']);a.plot(P[:,0],P[:,1],color=colors[m['name']],lw=2,label=m['name']+' (TCP)')
P=np.array(d['planned_base_mm']['nominal_hit']);a.plot(P[:,0],P[:,1],'r--',lw=1.5,label='Laser/seam crossing model')
a.set(xlabel='Base X [mm]',ylabel='Base Y [mm]',title='Top view: TCP does not pass through S/E');a.axis('equal');a.grid(alpha=.25);a.legend(fontsize=7,loc='best')
a=axs[1];a.plot([0,g['teach_length_mm']],[0,0],'ro-',lw=3,label='Old taught S-E')
for m in d['moves']:
 P=np.array(m['torch_seam_mm']);a.plot(P[:,0],P[:,2],color=colors[m['name']],lw=2,label=m['name'])
P=np.array(d['planned_seam_mm']['nominal_hit']);a.plot(P[:,0],P[:,2],'r--',label='Laser/seam crossing model')
a.set(xlabel='Along old taught seam from S [mm]',ylabel='Height above old plate plane [mm]',title='Side view: scan is above / behind laser hit');a.grid(alpha=.25)
a.annotate('TCP scan height ~229 mm',(-180,229),xytext=(-200,280),arrowprops={'arrowstyle':'->'},fontsize=9)
a=axs[2];nom=np.array(d['planned_seam_mm']['torch_tcp'])[0]
for i,l in enumerate(d['legs']):
 P=np.array(l['torch_seam_mm']);c=['#2364cc','#24a898'][i]
 a.plot(P[:,0]-nom[0],P[:,1]-nom[1],color=c,lw=1,label=f'Leg {i+1}: sideways deviation')
 a.plot(P[:,0]-nom[0],P[:,2]-nom[2],color=c,lw=1,ls='--',label=f'Leg {i+1}: height deviation')
a.set(xlabel='TCP travel along scan [mm]',ylabel='Deviation from nominal TCP line [mm]',title='Recorded joint feedback: sub-mm deviation');a.grid(alpha=.25);a.legend(fontsize=8)
fig.suptitle('bf930d0 real scan | 2026-11-06 | nominal mounting model; no new robot motion',fontsize=13)
fig.savefig(R/'scan_geometry.png',dpi=170);fig.savefig(R/'scan_geometry.pdf')
