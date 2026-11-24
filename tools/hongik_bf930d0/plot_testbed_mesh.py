from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
R=Path('/home/irs/Downloads/urdf_table_view_20261106');tri=np.load(R/'testbed_triangles_local.npy')*1000
fig=plt.figure(figsize=(11,7),constrained_layout=True)
for k,az in enumerate([-60,40]):
 ax=fig.add_subplot(1,2,k+1,projection='3d');norm=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);norm/=np.maximum(np.linalg.norm(norm,axis=1,keepdims=True),1e-9);shade=.45+.45*np.abs(norm@np.array([.4,.2,.89]));colors=np.column_stack([.32*shade,.57*shade,.76*shade,np.ones(len(tri))]);collection=Poly3DCollection(tri,facecolors=colors,edgecolors='none');ax.add_collection3d(collection)
 ax.set(xlim=(-500,500),ylim=(-300,300),zlim=(0,2200),xlabel='Local X [mm]',ylabel='Local Y [mm]',zlabel='Local Z [mm]',title=f'testbed_link collision mesh: view {k+1}');ax.set_box_aspect((1000,600,2200));ax.view_init(elev=18,azim=az)
fig.suptitle('Actual testbed_link_optimized.stl mesh | No robot arm/head meshes included',fontsize=12);fig.savefig(R/'testbed_mesh_only.png',dpi=160)
