"""Shared pytest configuration for tiered fast/slow and GPU-marked test suites."""

from __future__ import annotations

import pytest

_GPU_FIXTURES = frozenset(
    {
        "ieee_cuda",
        "cuda_ampere",
        "native_factory",
        "native_checks",
        "certified",
    }
)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="Include @pytest.mark.slow exhaustive Cartesian matrix and stress tests.",
    )


def _is_gpu_item(item: pytest.Item) -> bool:
    if item.get_closest_marker("gpu") is not None:
        return True
    fixturenames = getattr(item, "fixturenames", ())
    if any(name in _GPU_FIXTURES for name in fixturenames):
        return True
    callspec = getattr(item, "callspec", None)
    if callspec is not None and callspec.params.get("device") == "cuda":
        return True
    for marker in item.iter_markers("skipif"):
        reason = str(marker.kwargs.get("reason", "")).lower()
        if "explicit cpu" in reason:
            continue
        if any(token in reason for token in ("cuda", "gpu", "triton", "l4")):
            return True
    return False


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    for item in items:
        if _is_gpu_item(item) and item.get_closest_marker("gpu") is None:
            item.add_marker(pytest.mark.gpu)

    markexpr = config.getoption("-m") or ""
    if config.getoption("--run-slow") or "slow" in markexpr:
        return

    kept: list[pytest.Item] = []
    deselected: list[pytest.Item] = []
    for item in items:
        if item.get_closest_marker("slow") is not None:
            deselected.append(item)
        else:
            kept.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept
