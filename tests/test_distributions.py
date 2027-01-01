r"""Tests for the zuko.distributions module."""

import pytest
import torch

from torch.distributions import *

from zuko.distributions import *


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_truncated_narrow_intervals(dtype: torch.dtype) -> None:
    low = torch.tensor([0.0, 1e-9, 0.5, 1 - 1e-7], dtype=dtype)
    high = torch.tensor([1e-7, 2e-9, 1.0, 1.0], dtype=dtype)
    high[2] = torch.nextafter(low[2], high[2])
    base = Uniform(low.new_tensor(0.0), low.new_tensor(1.0))
    d = Truncated(base, low, high)
    x = d.rsample((256,))

    assert ((low <= x) & (x < high)).all()
    assert d.log_prob(x).isfinite().all()


def test_truncated_interior_probabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    low = torch.tensor(1e-9, requires_grad=True)
    high = torch.tensor(1e-7, requires_grad=True)
    d = Truncated(Uniform(0.0, 1.0), low, high)
    p = d.uniform.low + (d.uniform.high - d.uniform.low) / 8
    monkeypatch.setattr(d.uniform, "rsample", lambda shape: p)

    x = d.rsample()
    assert x == p
    grad_low, grad_high = torch.autograd.grad(x, (low, high))
    assert grad_low == 0.875
    assert grad_high == 0.125


@pytest.mark.parametrize("base", [Normal, Laplace])
def test_truncated_endpoints(base: type[Distribution], monkeypatch: pytest.MonkeyPatch) -> None:
    d = Truncated(base(0.0, 1.0))
    eps = torch.finfo(d.uniform.low.dtype).eps
    p = torch.tensor([0.0, eps / 16, 0.5, 1.0])
    monkeypatch.setattr(d.uniform, "rsample", lambda shape: p)

    assert d.rsample((4,)).isfinite().all()


def test_truncated_rounded_inverse(monkeypatch: pytest.MonkeyPatch) -> None:
    low = torch.tensor(2.0, dtype=torch.float32)
    high = torch.nextafter(low, low + 1)
    d = Truncated(Uniform(low, low + 1), low, high).expand((3,))
    p = torch.nextafter(d.uniform.high, d.uniform.low)
    monkeypatch.setattr(d.uniform, "rsample", lambda shape: p)

    assert (d.rsample() == low).all()


def test_truncated_log_prob_near_upper_bound() -> None:
    low = torch.tensor(-5.0, dtype=torch.float32)
    high = torch.tensor(-4.0, dtype=torch.float32)
    d = Truncated(Normal(low.new_tensor(0.0), 1.0), low, high)
    x = torch.nextafter(high, low)

    assert d.log_prob(x).isfinite()
    assert d.log_prob(high).isneginf()


@pytest.mark.parametrize("batch_shape", [(), (3,), (2, 3)])
def test_distributions(batch_shape: tuple[int, ...]) -> None:
    ds = [
        NormalizingFlow(ExpTransform(), Gamma(2.0 * torch.ones(batch_shape), 1.0)),
        Joint(Uniform(torch.zeros(batch_shape), 1.0), Normal(0.0, 1.0)),
        Mixture(Normal(torch.randn(*batch_shape, 2), 1.0), torch.randn(*batch_shape, 2)),
        GeneralizedNormal(2.0 * torch.ones(batch_shape)),
        DiagNormal(torch.zeros(*batch_shape, 2), torch.ones(*batch_shape, 2)),
        BoxUniform(-torch.ones(*batch_shape, 2), torch.ones(*batch_shape, 2)),
        TransformedUniform(ExpTransform(), -torch.ones(batch_shape), 1.0),
        Truncated(Normal(torch.zeros(batch_shape), 1.0), 1.0, 2.0),
        Truncated(Normal(0.0, 1.0), -torch.ones(batch_shape), torch.ones(batch_shape)),
        Joint(Truncated(Normal(0.0, 1.0), -torch.ones(batch_shape), 1.0), Normal(0.0, 1.0)),
        Sort(Normal(torch.zeros(batch_shape), 1.0), 2),
        TopK(Normal(torch.zeros(batch_shape), 1.0), 2, 3),
        Minimum(Normal(torch.zeros(batch_shape), 1.0), 3),
        Maximum(Normal(torch.zeros(batch_shape), 1.0), 3),
    ]

    shape = (2**16,)

    for d in ds:
        assert d.batch_shape == batch_shape, d

        # Shapes
        x = d.sample(shape)

        assert x.shape == shape + d.batch_shape + d.event_shape, d

        log_p = d.log_prob(x)

        assert log_p.shape == shape + d.batch_shape, d

        # Expectation
        lower, upper = x.min(dim=0).values, x.max(dim=0).values
        width = upper - lower

        x = Uniform(lower - width / 2, upper + width / 2).sample(shape)

        p = d.log_prob(x).exp().mean(dim=0)
        p = p * (2 * width).reshape(*batch_shape, -1).prod(dim=-1)

        assert torch.all((0.9 <= p) & (p <= 1.1)), d

        # Expand
        d = d.expand((32, *batch_shape))

        assert d.batch_shape == (32, *batch_shape), d

        x = d.sample()

        assert x.shape == d.batch_shape + d.event_shape, d

        log_p = d.log_prob(x)

        assert log_p.shape == d.batch_shape, d
