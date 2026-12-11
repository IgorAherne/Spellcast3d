"""Direct3D-V3 on a GTX 10xx (code/pixal3d/pixal3d/staged/direct3d_cards.py: the class Pascal and its functions), on
the CPU: what the class decides and installs through the real rule with the card named by PIXAL3D_CARD_SM, and the
arithmetic of its fp32 GEMMs and attention against references. The kernels' speed and the meshes are judged on a real
card (reports/direct3d-v3/OLDCARDS.md).

Runs in the pixal3d venv with the card hidden (CUDA_VISIBLE_DEVICES=-1); skipped in the hub venv (no torch).
"""

from __future__ import annotations

import sys
from typing import Any

import pytest

from spellcast import paths

torch = pytest.importorskip("torch")
if not (paths.PIXAL3D_DIR / "pixal3d" / "staged" / "direct3d_cards.py").is_file():
    pytest.skip("the Pixal3D checkout has no Direct3D-V3 geometry", allow_module_level=True)

sys.path.insert(0, str(paths.PIXAL3D_DIR))
try:
    from pixal3d.modules import precision, sage  # noqa: E402
    from pixal3d.staged import direct3d_cards as cards, direct3d_memory as memory    # noqa: E402
finally:
    sys.path.remove(str(paths.PIXAL3D_DIR))

F = torch.nn.functional


def test_a_gtx_10xx_alone_gets_the_pascal_kernels_and_every_other_class_keeps_its_own(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Through the real profile (PIXAL3D_CARD_SM): sm_61 decides with Pascal.kernels - the int8 linears by
    _int8_linears (PIXAL3D_INT8), SageAttention's Pascal kernel where PIXAL3D_SAGE is on and the install ran it on the
    card -, and every later class with its own class, never Pascal's."""
    monkeypatch.delenv("PIXAL3D_PRECISION", raising=False)
    monkeypatch.setattr(cards, "_int8_kernels", lambda: object())
    monkeypatch.setattr(cards, "_int8_linears", lambda device: linears)
    monkeypatch.setattr(sage, "ready", lambda device: ready)
    for name in ("Ampere", "Turing"):
        monkeypatch.setattr(getattr(cards, name), "kernels", staticmethod(
            lambda device, name=name: cards.Kernels(False, False, name.lower())))
    try:
        for sm, kind in (("61", "pascal"), ("75", "turing"), ("86", "ampere"), ("89", "ampere"), ("100", "ampere"),
                         ("120", "ampere")):
            monkeypatch.setenv("PIXAL3D_CARD_SM", sm)
            precision.reset()
            for linears, sage_env, ready, attention in ((True, "on", True, True), (False, "on", True, True),
                                                        (True, "off", True, False), (True, "on", False, False)):
                monkeypatch.setenv("PIXAL3D_SAGE", sage_env)
                got = cards.kernels(torch.device("cuda"))
                if kind == "pascal":
                    assert got == cards.Kernels(linears, attention, "pascal"), (linears, sage_env, ready)
                else:
                    assert got == cards.Kernels(False, False, kind), sm
    finally:
        precision.reset()


def test_the_pascal_class_puts_every_fp16_gemm_in_fp32_and_its_attention_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pascal.install: every nn.Linear left (all of them on the exact path, the int8 layers kept) as an Fp32Linear,
    the decoder's modulations through fp32_linear, and the attention SageAttention's (heads padded) or fp32 SDPA."""
    torch.manual_seed(5)        # (the fp16 reference's tolerance holds for these values, not for every draw)
    chosen: list = []
    monkeypatch.setattr(cards, "set_attention", lambda attend, words: chosen.append(attend))

    class Modulation(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.patches, self.channels, self.cut = 2, 3, 2 * 2 * 3
            self.register_buffer("weight", torch.randn(2 * 6 * 3, 16))
            self.register_buffer("bias", torch.randn(2 * 6 * 3))

        def group(self, y, which):
            raise AssertionError("the fp16 GEMM ran")

    kept = torch.nn.Module()                                # stands for an int8 layer: left as it is
    blocks = torch.nn.ModuleList([torch.nn.Module() for _ in range(2)])
    for block in blocks:
        block.adaLN_modulation, block.mlp = Modulation(), torch.nn.Linear(16, 8)
    model = torch.nn.Module()
    model.x_embedder, model.int8, model.decoder = torch.nn.Linear(8, 16), kept, torch.nn.Module()
    model.decoder.res_blocks = blocks
    for attention in (True, False):
        chosen.clear()
        cards.Pascal.install(model, torch.device("cpu"), cards.Kernels(True, attention, "pascal"))
        assert chosen == [cards.pascal_attention if attention else cards.fp32_attention]
    assert isinstance(model.x_embedder, cards.Fp32Linear) and model.int8 is kept
    assert all(isinstance(block.mlp, cards.Fp32Linear) for block in blocks)
    assert not any(type(m) is torch.nn.Linear for m in model.modules())
    y = torch.randn(5, 16)
    m = blocks[0].adaLN_modulation
    whole = F.linear(F.silu(y), m.weight, m.bias)
    shift, scale = m.group(y, 0)
    gate = m.group(y, 1)[0]
    assert shift.shape == (5, 2, 3) and shift.dtype == cards.DTYPE
    want = whole[:, :m.cut].reshape(5, 2, 2, 3)
    assert torch.allclose(shift.float(), want[:, :, 0], atol=2e-3) and torch.allclose(scale.float(), want[:, :, 1],
                                                                                         atol=2e-3)
    assert torch.allclose(gate.float(), whole[:, m.cut:].reshape(5, 2, 4, 3)[:, :, 0], atol=2e-3)


def test_fp32_linear_is_the_layer_in_slabs_of_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """fp32_linear: x @ W^T + b of fp16 weights computed in fp32 slab by slab (a small slab forces several), any
    leading dimensions, the answer fp16; with and without a bias."""
    monkeypatch.setattr(cards, "FP32_SLAB_VALUES", 3 * 64)
    g = torch.Generator().manual_seed(2)
    x = torch.randn((2, 37, 48), generator=g).half()
    w, b = (torch.randn((64, 48), generator=g) * 0.1).half(), torch.randn(64, generator=g).half()
    for bias in (b, None):
        got = cards.fp32_linear(x, w, bias)
        want = x.double() @ w.double().t() + (0 if bias is None else bias.double())
        assert got.shape == (2, 37, 64) and got.dtype == torch.float16
        assert torch.allclose(got.double(), want, atol=2e-2, rtol=2e-3)


def test_the_gtx_10xxs_attention_is_each_sequences_own(monkeypatch: pytest.MonkeyPatch) -> None:
    """fp32_attention: one sequence's attention (q [N, H, D], k / v [L, H, D]) on fp32 copies, the answer in q's dtype
    and layout; pascal_attention: SageAttention's call (old_card_attention, an exact stand-in at the kernel's 128-channel
    heads here, so the padding of Direct3D-V3's 96 and q's scale are what is checked) from the kernel's least row count
    on, fp32_attention under it."""
    g = torch.Generator().manual_seed(3)

    def reference(q, k, v):
        return F.scaled_dot_product_attention(q.double().transpose(0, 1), k.double().transpose(0, 1),
                                              v.double().transpose(0, 1)).transpose(0, 1)

    q, k, v = (torch.randn((n, 4, 96), generator=g) for n in (90, 77, 77))
    got = cards.fp32_attention(q.half(), k.half(), v.half())
    assert got.dtype == torch.float16 and got.shape == q.shape
    assert torch.allclose(got.double(), reference(q.half(), k.half(), v.half()), atol=2e-3)
    calls: list = []

    def kernel(q, k, v, int8pv=False):
        assert q.shape[-1] == k.shape[-1] == v.shape[-1] == sage.HEAD_DIM
        calls.append(q.shape[1])
        return F.scaled_dot_product_attention(q.double().transpose(1, 2), k.double().transpose(1, 2),
                                              v.double().transpose(1, 2), scale=sage.HEAD_DIM ** -0.5
                                              ).transpose(1, 2).to(q.dtype)

    monkeypatch.setattr(sage, "from_env", lambda: True)
    monkeypatch.setattr(sage, "ready", lambda device: True)
    monkeypatch.setattr(sage, "attention", kernel)
    q64 = q.double()
    got = cards.pascal_attention(q64, k.double(), v.double())
    assert calls == [90] and torch.allclose(got, reference(q64, k.double(), v.double()), atol=1e-9)
    short = q64[:40]
    got = cards.pascal_attention(short, k.double()[:40], v.double()[:40])
    assert calls == [90] and torch.allclose(got, reference(short, k.double()[:40], v.double()[:40]), atol=1e-6)


def test_the_memory_rule_takes_the_cards_path_and_leaves_the_other_classes_as_they_were() -> None:
    """sample_mib(tokens, use): a GTX 10xx's SageAttention adds its own attention figure to the int8 rule and its fp32
    GEMMs (linears not int8) their slabs (direct3d_memory.FIGURES); no other class's numbers change. Its measured peaks lie under it: 3,794 /
    4,986 / 6,018 MiB reserved at 55 k / 104 k / 131 k tokens (measured where the int8 weights saved 850 MiB, the rule
    now counts the 700 the layer-at-a-time loading saves: up to 150 more in hand)."""
    for tokens, measured in ((55_348, 3794), (103_516, 4986), (130_559, 6018)):
        pascal = memory.sample_mib(tokens, cards.Kernels(True, True, "pascal"))
        assert measured <= pascal < measured + 550, (tokens, pascal)
    for tokens in (24_355, 55_348, 103_516):
        both = memory.sample_mib(tokens, cards.Kernels(True, True, "ampere"))
        assert memory.sample_mib(tokens, cards.Kernels(True, True, "turing")) == both
        pascal = memory.FIGURES["pascal"]
        assert memory.sample_mib(tokens, cards.Kernels(True, True, "pascal")) == pytest.approx(
            both + tokens * (pascal.attention_kib_per_token - memory.ClassFigures().attention_kib_per_token) / 1024)
        exact = {card: memory.sample_mib(tokens, cards.Kernels(False, False, card))
                 for card in ("ampere", "turing", "pascal")}
        assert exact["ampere"] == exact["turing"] == exact["pascal"] - pascal.fp32_slabs_mib
        assert exact["ampere"] == memory.STAGE_WEIGHTS_MIB + memory.SAMPLE_BASE_MIB + tokens * 25.5 / 1024
