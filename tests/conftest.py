"""Shared setup of the test suite.

* JAX on the CPU (``JAX_PLATFORMS=cpu`` unless set: ``JAX_PLATFORMS=cuda,cpu`` for the ``gpu`` test), with
  ``jax_enable_x64`` on *before* SkewerJAX is imported (so that a test can opt into float64);
* the package's precision policy for the whole run from ``SKEWERJAX_PRECISION`` ("float32", the package default, or
  "float64"): the suite runs in both; a test that needs float64 opts in with
  ``helpers.float64_only``, and ``helpers.tol`` gives a tolerance per precision;
* the ``gpu`` test is skipped without a GPU visible to JAX;
* JAX's caches (compiled functions, and the arrays they hold) are cleared after each test file, as in SkewerJAX-core: the
  suite stays within the memory of GitHub's runners.
"""

import gc
import logging
import os
from functools import cache

os.environ.setdefault("JAX_PLATFORMS", "cpu")
logging.getLogger("jax._src.xla_bridge").setLevel(logging.CRITICAL)
import jax

jax.config.update("jax_enable_x64", True)

import pytest
import skewerjax.config

skewerjax.config.set_precision(os.environ.get("SKEWERJAX_PRECISION", "float32"))  # the run's precision (default: the package's)


@cache
def gpu_available() -> bool:
    try:
        return any(d.platform == "gpu" for d in jax.devices())
    except RuntimeError:
        return False


def pytest_runtest_teardown(item, nextitem):
    if nextitem is None or nextitem.module is not item.module:  # the last test of a file
        jax.clear_caches()
        gc.collect()


def pytest_collection_modifyitems(config, items):
    for item in items:
        if item.get_closest_marker("gpu") and not gpu_available():
            item.add_marker(pytest.mark.skip(reason="needs a GPU visible to JAX (run with JAX_PLATFORMS=cuda,cpu)"))
