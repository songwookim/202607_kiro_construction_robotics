"""2D live-URDF table collision geometry view; saved data only."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull
R=Path('/home/irs/Downloads/urdf_table_view_20261106');meta=json.loads((R/'geometry.json').read_text());data=np.load(R/'fixed_geometry_mm.npz');sel=json.loads(Path('/home/irs/Downloads/hongik_run_bf930d0_184mm_20261106/teaching_selection.json').read_text());seam=np.array([sel['S_mm'],sel['E_mm']]);piece=json.loads(Path('/home/irs/Downloads/hongik_resume_184mm_20261106/placed_specimen_bounds.json').read_text());vmin=np.min([p['min_mm'] for p in piece.values()],axis=0);vmax=np.max([p['max_mm'] for p in piece.values()],axis=0)
fig,axs=plt.subplots(1,3,figsize=(15,6),constrained_layout=True)
views=[(0,1,'Top view: X-Y','X [mm]','Y [mm]'),(1,2,'Side view: Y-Z','Y [mm]','Z [mm]'),(0,2,'Front view: X-Z','X [mm]','Z [mm]')]
for ax,(i,j,title,xlabel,ylabel) in zip(axs,views):
 seen=set()
 for part in meta['parts']:
  v=data[part['key']];P=np.unique(v[:,[i,j]],axis=0)
  if len(P)<3:continue
  try:P=P[ConvexHull(P).vertices]
  except Exception:continue
  table=part['link']=='testbed_link';label='URDF testbed collision parts' if table else 'Fixed robot base bodies'
  ax.add_patch(Polygon(P,closed=True,facecolor='#5a8cba' if table else '#999999',edgecolor='#225580' if table else '#555555',alpha=.22 if table else .10,lw=.7,label=label if label not in seen else None));seen.add(label)
 ax.plot(0,0,'k+',ms=10,mew=2,label='robot_base_link origin')
 # Axis-aligned envelope only: not actual contact/collision shape.
 rect=np.array([[vmin[i],vmin[j]],[vmax[i],vmin[j]],[vmax[i],vmax[j]],[vmin[i],vmax[j]]]);ax.add_patch(Polygon(rect,fill=False,ls='--',ec='#ee9a00',lw=1.5,label='Placed specimen bounding envelope'))
 ax.plot(seam[:,i],seam[:,j],'-o',c='#d5008f',lw=2.5,ms=5,label='New 184 mm rough teaching')
 for label,p in zip(['S','E'],seam):ax.annotate(label,(p[i],p[j]),xytext=(6,5),textcoords='offset points',color='#b00075',weight='bold')
 ax.set(title=title,xlabel=xlabel,ylabel=ylabel);ax.grid(alpha=.25);ax.set_aspect('equal',adjustable='box')
axs[0].set_xlim(-600,650);axs[0].set_ylim(-1850,400)
axs[1].set_xlim(-1850,400);axs[1].set_ylim(-400,1900)
axs[2].set_xlim(-600,650);axs[2].set_ylim(-400,1900)
axs[0].legend(fontsize=7,loc='upper right')
fig.suptitle('RUNNING URDF: table collision geometry + robot base + scan teaching\nFrame: robot_base_link | Units: mm | Blue = URDF model, not a measured real table',fontsize=12)
fig.savefig(R/'live_urdf_table_2d.png',dpi=170);fig.savefig(R/'live_urdf_table_2d.pdf')
# Focused top view to make the Y separation readable.
fig,ax=plt.subplots(figsize=(8,6),constrained_layout=True)
for p in meta['parts']:
 if p['link']!='testbed_link':continue
 v=data[p['key']];P=np.unique(v[:,[0,1]],axis=0)
 if len(P)<3:continue
 try:P=P[ConvexHull(P).vertices]
 except Exception:continue
 ax.add_patch(Polygon(P,facecolor='#5a8cba',edgecolor='#225580',alpha=.25,lw=.7))
rect=np.array([[vmin[0],vmin[1]],[vmax[0],vmin[1]],[vmax[0],vmax[1]],[vmin[0],vmax[1]]]);ax.add_patch(Polygon(rect,fill=False,ls='--',ec='#dd8a00',lw=2,label='New specimen bounding envelope'))
ax.plot(seam[:,0],seam[:,1],'-o',c='#d5008f',lw=3,label='184 mm scan teaching')
for name,p in zip(['S','E'],seam):ax.annotate(name,p[:2],xytext=(8,6),textcoords='offset points',color='#b00075',weight='bold')
ax.annotate('',xy=(90,-1350),xytext=(90,vmin[1]),arrowprops={'arrowstyle':'<->','color':'red','lw':1.8});ax.text(100,-1315,'75.5 mm Y separation\nat specimen height',color='red',fontsize=9)
ax.axhline(-1350,ls=':',c='#225580',lw=1);ax.text(-220,-1342,'Main table body front: Y=-1350 mm',color='#225580',fontsize=8)
ax.set(xlim=(-500,500),ylim=(-1730,-970),xlabel='robot_base_link X [mm]',ylabel='robot_base_link Y [mm]',title='URDF table and new teaching: top-view detail\nBlue parts are projected from all heights');ax.set_aspect('equal');ax.grid(alpha=.25);ax.legend(fontsize=8,loc='lower center');fig.savefig(R/'live_urdf_table_top_detail.png',dpi=170)
print(R/'live_urdf_table_2d.png')
