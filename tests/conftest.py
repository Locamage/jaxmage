"""Runs the tests on 4 host CPU devices with fast LLVM codegen, periodic JIT cache cleanup, and PYTEST_SHARD=i/n sharding."""

import gc
import os

import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
_flags = os.environ.get("XLA_FLAGS", "--xla_force_host_platform_device_count=4")
if os.environ.get("JAX_PLATFORMS") == "cpu" and "--xla_backend_optimization_level" not in _flags:
    _flags = f"{_flags} --xla_backend_optimization_level=1".strip()
os.environ["XLA_FLAGS"] = _flags

_completed = 0


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Selects shard `i` of `n` (1-indexed) when `PYTEST_SHARD=i/n` is set."""
    spec = os.environ.get("PYTEST_SHARD")
    if not spec:
        return
    idx_s, total_s = spec.split("/")
    idx, total = int(idx_s), int(total_s)
    if not 1 <= idx <= total:
        raise ValueError(f"invalid PYTEST_SHARD={spec!r}: expected 1 <= i <= n")
    items[:] = items[idx - 1 :: total]


def pytest_runtest_teardown(item: pytest.Item) -> None:
    """Reclaims CPU LLVM JIT mappings periodically so single-process runs stay below Linux vm.max_map_count."""
    global _completed
    _completed += 1
    if _completed % 20 == 0 or "across_topologies" in item.name:
        import jax

        jax.clear_caches()
        gc.collect()
