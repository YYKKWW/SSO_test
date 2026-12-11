import numpy as np
import pytest
import torch

from scripts.manifold.gqa_gradient_origin import (
    analyze, budget, cross_terms, paired_shuffle, polar, tangent, unit,
)
from scripts.manifold.score_projection_budget import score


def test_feasible_budget():
    rng = np.random.default_rng(9)
    for shape in [(10,4),(4,10),(5,5)]:
        q = unit(rng.normal(size=shape))
        x = rng.normal(size=shape)+10*q
        t = tangent(q,x)
        a,_ = polar(x)
        b,s = polar(t)
        for tol in [0.,.01,2.]:
            d,row = budget(q,a,b,t,s.sum(),tol)
            assert np.linalg.norm(d,2) <= 1+1e-10
            assert row["actual_gap"] <= tol+1e-10
            if tol == .01:
                assert row["weight_B"] > 0
            else:
                assert np.allclose(d,b if tol==0 else a)


def test_archived_gap_and_equal_angle_match_direct_products():
    rng = np.random.default_rng(2026)
    q = unit(rng.normal(size=(9,5)))
    x = rng.normal(size=q.shape)
    t = tangent(q,x)
    pair, polar_factors = {}, []
    for name,z in zip("AB",(x,t)):
        u,s,v = np.linalg.svd(z,full_matrices=False)
        pair[name] = dict(rank64=len(s),sigma=s,c=((q@v.T)*u).sum(0))
        polar_factors.append(u@v)
    a,b = polar_factors
    gap,_,ratio = score(dict(pair=pair,tangent_cos=0.))
    assert gap == pytest.approx(1-np.sum(t*a)/np.sum(t*b))
    assert ratio == pytest.approx(np.sum(t*unit(tangent(q,a)))/np.sum(t*unit(tangent(q,b))))


def test_tangent_compression_matches_direct_projection():
    from scripts.manifold.decompose_tangent_spectrum import factors

    rng = np.random.default_rng(29)
    q = unit(rng.normal(size=(11,7)))
    x = tangent(q,rng.normal(size=q.shape))
    u,s,v = np.linalg.svd(x,full_matrices=False)
    modes = np.stack([np.outer(left,right) for left,right in zip(u.T,v)])
    c = np.einsum("ijk,jk->i",modes,q)
    projected = np.stack([tangent(q,z) for z in modes])
    compression = np.einsum("ijk,ljk->il",modes,projected)
    f = factors(dict(rank64=len(s),sigma=s,c=c))
    assert np.linalg.eigvalsh(compression)[0] == pytest.approx(f["restricted_min_eigenvalue"])
    assert np.allclose(np.linalg.eigvalsh(compression)[1:],1)
    assert f["spread"]*f["capture"]*f["alignment"] == pytest.approx(abs(np.sum(q*unit(u@v))))


def test_shuffle_preserves_position_and_stream():
    h = torch.arange(48.).reshape(4,3,2,2)
    before = torch.get_rng_state()
    y = paired_shuffle(h.flatten(0,2),2,3,torch.Generator().manual_seed(45)).reshape_as(h)
    assert torch.equal(before,torch.get_rng_state())
    assert not torch.equal(h,y)
    for i in range(3):
        assert torch.equal(h[:,i].flatten().sort().values,y[:,i].flatten().sort().values)


def test_reconstruction_and_guard():
    gen = torch.Generator().manual_seed(23)
    h,d = [torch.randn(24,n,generator=gen) for n in (5,8)]
    rows = torch.tensor([0,2,4,6])
    raw,mean,center = cross_terms(h,d[:,rows])
    assert torch.allclose(center,(d[:,rows]-d[:,rows].mean(0)).T@(h-h.mean(0)),atol=2e-6)
    pairs = list(zip(h.chunk(4),d.chunk(4)))
    g = .22*raw
    args = (pairs,rows,torch.ones_like(g))
    rest = (.05*g,.0975*g,.95,2,3,None)
    out,_ = analyze(*args,g,*rest)
    assert out["scale"] == pytest.approx(.22)
    assert len(out["shuffles"]) == 8
    assert out["relative_error"] < 1e-6
    with pytest.raises(ValueError):
        analyze(*args,g.flip(0),*rest)
