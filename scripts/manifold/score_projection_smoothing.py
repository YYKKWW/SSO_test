"""Offline regularized polar on archived projected inputs. No gradients are recomputed."""
import json
import sys
from pathlib import Path

import numpy as np

from score_projection_budget import observations

root = Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/"projects/SSO_test-gqa-spectrum-20261210/results/manifold"
out=[]
for arm in ("aa","bb"):
    rows=observations(root,arm)
    for step in (40,80,115,200,320,400,500):
        sample=[r["pair"]["B"] for r in rows if r["step"]==step]
        assert len(sample)==21
        for k in (0.,.5,1.,2.,4.,8.,16.):
            scores=[]
            for p in sample:
                s,c=map(np.asarray,(p["sigma"],p["c"]))
                assert len(s)==p["rank64"]
                h=s/np.hypot(s,k*np.median(s))
                radial=h@c/np.linalg.norm(h)
                angle=np.degrees(np.arcsin(abs(radial)))
                gap=1-s@h/s.sum()
                # Tangential cosine with projected Nesterov input, not an independent gradient.
                a=s@c
                gain=(s@h-a*(h@c))/(np.sqrt(s@s-a*a)*np.sqrt(h@h-(h@c)**2))
                scores.append([angle,gap,gain])
            ang,gap,gain=np.median(scores,axis=0)
            out.append(dict(trajectory=arm.upper()[0],step=step,k=k,angle_deg=ang,
                            relative_gap=gap,p90_gap=np.percentile(np.array(scores)[:,1],90),
                            tangent_cos=gain))
print(json.dumps(out))
