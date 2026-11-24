from pathlib import Path
import json
import numpy as np
from scan_l0.kiro_ends import _load_leg
from scan_core.reconstruct import profiles_to_base
R=Path('/home/irs/Downloads/hongik_run_bf930d0_20261106/rough_reteach');CAP=Path('/home/irs/hongik_fine_sensing_bf930d0/runs/acq/ps20261106112459535_S1_cap');log=json.loads((CAP/'run_log.json').read_text());S=np.array(log['inputs']['rough_start_m']);E=np.array(log['inputs']['rough_end_m']);u=(E-S)/np.linalg.norm(E-S);n=np.array(log['inputs']['job']['surface_normal']);w=np.cross(n,u);axes=np.array([u,w,n]);meta={'S':S.tolist(),'E':E.tolist(),'axes':axes.tolist(),'legs':[]}
for i,f in enumerate(sorted(CAP.glob('legs/*/raw.npz'))):
 d=_load_leg(str(f));res=d['res'];idx=np.flatnonzero(~res.unsynced & ~res.ts_flag)[::3]
 P=profiles_to_base(res.T_base_flange[idx],d['calib'].T_flange_opt,res.x_mm[idx],res.z_mm[idx],res.valid[idx]);Q=(P-S)@axes.T*1000
 np.savez_compressed(R/f'cloud_{i}.npz',local=Q,valid=res.valid[idx],row=idx,t=res.t_acq_s[idx])
 v=Q[np.isfinite(Q).all(axis=-1)];print(i,'point count',len(v),'quantiles s,w,h',np.quantile(v,[0,.01,.1,.5,.9,.99,1],axis=0),flush=True)
 meta['legs'].append({'raw':str(f),'n_profiles':res.n_profiles,'sampled_rows':len(idx)})
(R/'reconstruction.json').write_text(json.dumps(meta,indent=2))
