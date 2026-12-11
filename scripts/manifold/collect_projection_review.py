"""Export only scalar observations from the matched 3B experiments."""
import json
import re
from pathlib import Path

import numpy as np

runs = {
    "elr-crossover-20261204-v2": [4545791,4545792],
    "mla-3b-20261207-v4": [4566405,4566406],
    "projection-replication-20261208": [4573700,4573701,4573789,4573790],
    "normal-momentum-20261209": [4574664,4574665],
}
out=[]
for project, ids in runs.items():
    root=Path.home()/"projects"/("SSO_test-"+project)
    for job in ids:
        log,=(root/"logs").glob(f"*_{job}.out")
        d=root/"results/manifold"/log.stem.rsplit("_",1)[0]
        def read(name):
            return json.loads((d/name).read_text())
        assert read("completion.json")["exit_code"]==0
        cfg=read("resolved_config.json")
        assert cfg["train_iters"]==11445
        vals={int(k):float(v) for k,v in re.findall(
            r"validation loss at iteration\s+(\d+)(?: on validation set)?\s*\| lm loss value:\s*([\d.Ee+-]+)",log.read_text())}
        late=[*range(9000,11401,200),11445]
        assert all(k in vals for k in late), (job,list(vals)[-4:])
        fields=read("elr_vectors.json")["fields"]
        x=np.load(d/"elr_vectors.npy",mmap_mode="r")
        ang=np.median(np.degrees(np.arcsin(np.clip(abs(x[:500,:,fields.index("polar_radial_cosine")]),0,1))),axis=1)
        rule="half" if job==4574665 else "A" if job in (4545791,4566405,4573700,4573789,4574664) else "B"
        out.append(dict(job=job,arch="MLA" if "mlacmp" in d.name else "GQA",seed=cfg["training"]["seed"],
                        rule=rule,final=vals[11445],late=round(float(np.mean([vals[k] for k in late])),7),
                        peak=round(float(ang.max()),4),peak_step=int(ang.argmax())+1,
                        angle500=round(float(ang[499]),4),validation=vals,
                        angles=[round(float(v),4) for v in ang]))
print(json.dumps(out,separators=(",",":")))
