"""Pytest configuration for Quantum-QRNG.

1. Pre-loads ``qiskit_aer`` before per-file test collection capture hooks modify
   Windows file descriptors, preventing intermittent ``0xc0000008`` DLL errors.
2. Uses a temp-backed ``stevedore`` cache directory during test runs so
   ``generate_preset_pass_manager`` never stalls trying to write to a restricted
   ``LOCALAPPDATA`` path.
"""

from __future__ import annotations

import os
import tempfile

import qiskit_aer  # noqa: F401
import stevedore._cache as _stevedore_cache

_test_cache_dir = os.path.join(tempfile.gettempdir(), "quantum_qrng_stevedore_cache")
os.makedirs(_test_cache_dir, exist_ok=True)
_stevedore_cache._c._dir = _test_cache_dir
