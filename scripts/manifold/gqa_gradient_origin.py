"""Read-only, single-GPU probes. Layer numbers in the output are one-based."""
import json
import re
from pathlib import Path

import numpy as np
import torch

TARGETS = {(1, "mlp.gate"), (15, "mlp.gate"), (28, "mlp.gate"), (15, "attention.o")}
STEPS = [1, 20, 40, 80, 115, 150, 200, 300, 400, 500]


def unit(x):
    return x / max(np.linalg.norm(x), 1e-100)


def spectrum(s):
    p = unit(s)**2
    if not p[0]:
        return dict(top=0., stable=0., r99=0, weak=0.)
    return dict(top=float(p[0]), stable=float(1/p[0]),
                r99=int(np.searchsorted(p.cumsum(), .99)+1), weak=float(p[len(s)//2:].sum()))


def polar(x):
    u, s, v = np.linalg.svd(x, full_matrices=False)
    keep = s > s[0]*max(x.shape)*np.finfo(float).eps
    return u[:, keep] @ v[keep], s


def tangent(q, x):
    return x - np.sum(q*x)*q


def degrees(q, x):
    return float(np.degrees(np.arcsin(np.clip(np.sum(q*unit(x)), -1., 1.))))


def budget(q, a, b, x, optimum, tolerance=.01):
    # Closest to ambient along the feasible segment [a,b] with bounded raw LMO gap.
    if optimum <= 0:
        raise ValueError("undefined relative LMO gap")
    gap = max(0., float(1-np.sum(a*x)/optimum))
    weight = max(0., 1-tolerance/gap) if gap else 0.
    d = (1-weight)*a + weight*b
    actual = float(1-np.sum(d*x)/optimum)
    if actual > tolerance+1e-9:
        raise ValueError("budget exceeded")
    return d, dict(ambient_gap=gap, weight_B=weight, actual_gap=actual, angle=degrees(q, d),
                   cos_A=float(np.sum(unit(tangent(q,a))*unit(tangent(q,d)))),
                   cos_B=float(np.sum(unit(tangent(q,b))*unit(tangent(q,d)))))


def probe(q, x, budgets=False):
    x = unit(x)
    y = tangent(q, x)
    a, s = polar(x)
    b, t = polar(y)
    radial = [np.sum(q*unit(polar(x+v*q)[0])) for v in (-.01,.01)]
    result = dict(spec=spectrum(s), projected_spec=spectrum(t), normal=float(np.sum(x*q)),
                  angle_A=degrees(q,a), angle_B=degrees(q,b), sensitivity=float((radial[1]-radial[0])/.02),
                  equal_angle_cos=float(np.sum(unit(tangent(q,a))*unit(tangent(q,b)))))
    if budgets and t.sum() > 0:
        result["budgets"] = {str(e): budget(q,a,b,y,t.sum(),e)[1] for e in (.001,.01,.05)}
    return result


def cross_terms(h, delta):
    raw = delta.T @ h
    mean = delta.sum(0)[:,None] * h.mean(0)[None,:]
    return raw, mean, raw-mean


def paired_shuffle(h, batch, length, generator):
    # Megatron [sequence, batch, hidden]. Permute examples, not positions.
    v = h.reshape(-1,length,batch,h.shape[-1]).transpose(1,2).reshape(-1,length,h.shape[-1])
    perm = torch.randperm(len(v), generator=generator, device=h.device)
    return v[perm].reshape(-1,batch,length,h.shape[-1]).transpose(1,2).reshape_as(h)


def cpu(x):
    return x.detach().double().cpu().numpy()


def marginal(x):
    gram = cpu(x.T @ x)
    return spectrum(np.sqrt(np.maximum(np.linalg.eigvalsh(gram)[::-1], 0)))


def analyze(pairs, rows, w, grad, momentum, source, beta, batch, length, previous):
    hs, ds = zip(*pairs)
    h = torch.cat(hs).float()
    d = torch.cat(ds).index_select(1,rows).float()
    if len(h) != len(pairs)*batch*length or len(d) != len(h):
        raise ValueError("unexpected token count")
    raw, mean, centered = cross_terms(h,d)
    # Account for global clipping / loss scale by fitting ONE positive scalar.
    scale = float((raw*grad).sum()/raw.square().sum())
    error = float((scale*raw-grad).norm()/grad.norm())
    if not (scale > 0 and error < .02):
        raise ValueError(f"gradient reconstruction mismatch: scale={scale}, relative error={error}")
    q, g, m, s = map(cpu,(w,grad,momentum,source))
    q = unit(q)
    fixed = s-(1-beta*beta)*g
    out = dict(tokens=len(h), scale=scale, relative_error=error,
               H=marginal(h), Delta=marginal(d), centered_H=marginal(h-h.mean(0)),
               centered_Delta=marginal(d-d.mean(0)), mean_norm_ratio=float(mean.norm()/raw.norm()),
               centered_norm_ratio=float(centered.norm()/raw.norm()),
               cross_over_energy=float(2*(mean*centered).sum()/raw.square().sum()),
               G=probe(q,g), M=probe(q,m), S=probe(q,s,True))
    def intervention(z):
        z = cpu(z)*scale
        return dict(G=probe(q,z), S=probe(q,fixed+(1-beta*beta)*z))
    out["centered"] = intervention(centered)
    out["mean_only"] = intervention(mean)
    out["micro"] = {}
    for n in (1,len(pairs)//2):
        end = n*batch*length
        out["micro"][n] = intervention((d[:end].T @ h[:end])*(len(pairs)/n))
    generator = torch.Generator(device=h.device).manual_seed(28741)
    out["shuffles"] = []
    for _ in range(8):
        shuffled = d.T @ paired_shuffle(h,batch,length,generator)
        out["shuffles"].append(dict(raw=intervention(shuffled), centered=intervention(shuffled-mean)))
    u, _, v = np.linalg.svd(g,full_matrices=False)
    frames = (u[:,:4],v[:4].T)
    if previous is not None:
        out["overlap_previous_sample"] = [float(np.linalg.norm(a.T@b)**2/a.shape[1])
                                          for a,b in zip(frames,previous)]
    return out, frames


class GradientProbe:
    def __init__(self, model, cfg):
        self.step = 1
        self.steps = set(cfg["gradient_probe"]["steps"])
        self.batch = cfg["training"]["micro_batch"]
        self.count = cfg["training"]["global_batch"]//self.batch
        self.length = cfg["model"]["seq_length"]
        self.output = Path(cfg["run_dir"])/"gradient_origin.jsonl"
        self.output.touch(exist_ok=False)
        self.frames = {}
        self.samples = {}
        self.hooks = []
        self.seen = set()
        for name, module in model.named_modules():
            match = re.search(r"layers\.(\d+)\.(mlp\.linear_fc1|self_attention\.linear_proj)$",name)
            if match:
                key = (int(match[1])+1,"mlp.gate" if match[2].startswith("mlp") else "attention.o")
                if key in TARGETS:
                    self.samples[key] = []
                    self.hooks.append(module.register_forward_hook(self.capture(key),with_kwargs=True))
        if set(self.samples) != TARGETS or len(self.hooks) != len(TARGETS):
            raise ValueError("expected four local, unfused linear modules")

    def capture(self,key):
        def hook(module,args,kwargs,result):
            if self.step not in self.steps or not module.training or not torch.is_grad_enabled():
                return
            x = args[0] if args else kwargs["input_"]
            y = result[0] if isinstance(result,tuple) else result
            if tuple(x.shape[:2]) != (self.length,self.batch):
                raise ValueError(f"unexpected layout {x.shape}")
            h = x.detach().reshape(-1,x.shape[-1]).clone()
            def collect(d):
                self.samples[key].append((h,d.detach().reshape(-1,d.shape[-1]).clone()))
            y.register_hook(collect)
        return hook

    def attach(self,opt):
        original = opt.trace.measure
        def measure(param,i,w,updated,step,**kw):
            if step in self.steps:
                spec = param.manifold_spec[i]
                layer = int(re.search(r"layers\.(\d+)\.",spec["aus_parameter"])[1])+1
                key = (layer,spec["label"])
                if key in TARGETS:
                    if len(self.samples[key]) != self.count or (step,key) in self.seen:
                        raise ValueError(f"unexpected captures {step} {key}: {len(self.samples[key])}")
                    result,self.frames[key] = analyze(self.samples[key],opt._row_indices[param][i],w,
                        kw["gradient"],kw["momentum"],kw["source"],.95,self.batch,self.length,self.frames.get(key))
                    self.samples[key].clear()
                    self.seen.add((step,key))
                    result.update(step=step,layer=layer,label=key[1])
                    with self.output.open("a") as f:
                        f.write(json.dumps(result,allow_nan=False)+"\n")
                    print("GRADIENT_PROBE",step,key,result["relative_error"],result["G"]["spec"],flush=True)
            return original(param,i,w,updated,step,**kw)
        opt.trace.measure = measure

    def finish(self):
        for hook in self.hooks:
            hook.remove()
        if self.seen != {(s,k) for s in self.steps for k in TARGETS}:
            raise ValueError("missing gradient probes")
        return len(self.seen)
