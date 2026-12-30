"""Check the closed-form likelihood against scipy on random parameters."""
import numpy as np
from core import Model, PARENTS, FAMILIES, draw_sample


def test_nll_matches_scipy():
    rng = np.random.default_rng(0)
    for fam in FAMILIES:
        x = draw_sample(PARENTS[fam], 20, 1, rng)
        m = Model(fam, x)
        for bounded in (False, True):
            if bounded and not m.bounded():
                continue
            for _ in range(20):
                phi = m.start(fam, None, bounded) if False else None
                k = {"exponential": 1}.get(fam, 3 if fam in (
                    "generalized extreme value", "generalized pareto",
                    "lognormal", "gamma") else 2)
                phi = rng.normal(0, 0.3, k)
                if fam == "uniform":
                    phi = np.array([x.min() - 0.1, np.log(np.ptp(x) + 0.3)])
                ref = -np.sum(m.dist(phi, bounded).logpdf(x))
                got = m.nll(phi, bounded)
                if np.isfinite(ref):
                    assert abs(got - ref) < 1e-8 * max(1, abs(ref)), (fam, phi, got, ref)
                else:
                    assert not np.isfinite(got), (fam, phi, got, ref)


if __name__ == "__main__":
    test_nll_matches_scipy()
    print("nll matches scipy for all families")
