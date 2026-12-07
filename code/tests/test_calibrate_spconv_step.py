"""The calibration's spconv step (code/pixal3d/pixal3d/calibrate.py `_spconv`): spconv's kernel choice for Hi3D's
convolutions. On a GTX 10xx those run as products on torch.mm (spconv's Native algorithm: no kernel to choose, and
spconv's GEMM kernels cannot be compiled there), so the step passes without timing anything; every other card times
them as before. Through the real rule, the card named by PIXAL3D_CARD_SM.

Runs in the pixal3d venv, with the card hidden and pytest from code/logs/profiling/pytools:
    set CUDA_VISIBLE_DEVICES=-1
    set PYTHONPATH=code\\logs\\profiling\\pytools
    code\\venvs\\pixal3d\\Scripts\\python.exe -m pytest -p no:cacheprovider code\\tests\\test_calibrate_spconv_step.py -q
Skipped in the hub venv (no torch).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from spellcast import paths

torch = pytest.importorskip("torch")
pytest.importorskip("spconv.pytorch")
if not (paths.PIXAL3D_DIR / "pixal3d" / "calibrate.py").is_file():
    pytest.skip("the Pixal3D checkout is not here", allow_module_level=True)

sys.path.insert(0, str(paths.PIXAL3D_DIR))
try:
    from pixal3d import calibrate                                       # noqa: E402
    from pixal3d.modules import precision                               # noqa: E402
    from pixal3d.modules.sparse.conv import conv_spconv                 # noqa: E402
finally:
    sys.path.remove(str(paths.PIXAL3D_DIR))


def test_the_spconv_step_times_nothing_where_hi3ds_convolutions_are_products(tmp_path: Path,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    hi3d = tmp_path / "hi3d"
    (hi3d / "sparc3d" / "ops").mkdir(parents=True)
    (hi3d / "sparc3d" / "__init__.py").write_text("", encoding="utf-8")
    (hi3d / "sparc3d" / "ops" / "__init__.py").write_text("", encoding="utf-8")
    (hi3d / "sparc3d" / "ops" / "spconv_tuning.py").write_text(
        "def calibrate(device, say=None, pause=None):\n    return {'ok': True, 'entries': ['timed']}\n", encoding="utf-8")
    monkeypatch.setenv("SPELLCAST_HI3D_CODE", str(hi3d))
    monkeypatch.delenv("PIXAL3D_PRECISION", raising=False)
    monkeypatch.setattr(conv_spconv.spconv_ops, "indice_conv", conv_spconv.spconv_ops.indice_conv)
    for name in [n for n in sys.modules if n == "sparc3d" or n.startswith("sparc3d.")]:
        monkeypatch.delitem(sys.modules, name)
    try:
        for sm, products in (("61", True), ("75", False), ("86", False), ("89", False), ("100", False),
                             ("120", False)):
            monkeypatch.setenv("PIXAL3D_CARD_SM", sm)
            monkeypatch.setattr(conv_spconv, "_torch_products", None)
            precision.reset()
            found: Any = calibrate._spconv("cpu", None)
            assert found["ok"] and "skipped" not in found, sm
            assert found["entries"] == ([] if products else ["timed"]), sm
    finally:
        precision.reset()
        for name in [n for n in sys.modules if n == "sparc3d" or n.startswith("sparc3d.")]:
            sys.modules.pop(name, None)
        if str(hi3d) in sys.path:
            sys.path.remove(str(hi3d))
