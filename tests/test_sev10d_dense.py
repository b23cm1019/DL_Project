"""CPU checks for Sev10D dense supervision, the DCPT decoder tap and the Stage 3 spatial restorer."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from basicsr.archs.decoder_tap_severity_head_arch import DecoderTapSeverityHead  # noqa: E402
from basicsr.archs.nafnet_arch import NAFNet  # noqa: E402
from basicsr.archs.spatial_conditioned_arch import SpatialConditionedNAFNet, SpatialConditionedRestormer  # noqa: E402
from basicsr.data.sev10d_dataset import augment_chw, dense_bins, shift_crop  # noqa: E402
from sev10d import ops  # noqa: E402
from sev10d.types import TYPES  # noqa: E402

SMALL = dict(width=8, enc_blk_nums=[1, 1, 1, 2], middle_blk_num=1, dec_blk_nums=[1, 1, 1, 1], window_size=16)


def test_shift_crop_integer_offset_is_slicing_and_fraction_interpolates():
    m = np.random.default_rng(0).random((5, 20, 30)).astype(np.float32)
    assert np.allclose(shift_crop(m, 3.0, 7.0, 16, 16), m[:, 3:19, 7:23])
    half = shift_crop(m, 3.5, 7.0, 4, 4)
    assert np.allclose(half, 0.5 * (m[:, 3:7, 7:11] + m[:, 4:8, 7:11]), atol=1e-6)


def test_augment_chw_matches_image_augment():
    img = np.random.default_rng(1).random((16, 24, 3)).astype(np.float32)
    chw = img.transpose(2, 0, 1).copy()
    for status in [(True, False, False), (False, True, True), (False, False, True)]:
        ref = img.copy()
        if status[0]:
            ref = ref[:, ::-1]
        if status[1]:
            ref = ref[::-1]
        if status[2]:
            ref = ref.transpose(1, 0, 2)
        assert np.array_equal(augment_chw(chw, status), ref.transpose(2, 0, 1))


def test_cell_map_grid_and_pooling():
    s = np.zeros((20, 17), np.float32)
    s[9, 3] = 1.0
    assert ops.pool_map(s, "max").shape == (3, 3) and ops.pool_map(s, "max")[1, 0] == 1.0
    assert np.isclose(ops.pool_map(s, "mean")[1, 0], 1 / 64)


def test_dense_bins():
    edges = {"presence_lo": 0.02, "presence_hi": 0.06,
             "types": {t: {"mode": "local", "edges": [0.2, 0.4]} for t in ops.SPATIAL_TYPES}}
    edges["types"]["inpaint"] = {"mode": "global", "edges": None}
    bins = np.zeros(len(TYPES), np.int64)
    bins[TYPES.index("haze")], bins[TYPES.index("noise")] = 1, 2
    mask = np.ones(len(TYPES), np.float32)
    mask[TYPES.index("jpeg")] = 0
    strength = np.zeros((len(ops.SPATIAL_TYPES), 1, 4), np.float32)
    strength[ops.SPATIAL_TYPES.index("haze")] = [[0.01, 0.04, 0.3, 0.5]]
    out = dense_bins(strength, bins, mask, edges)
    assert out[TYPES.index("haze")].tolist() == [[0, -1, 2, 3]]          # local bins from strength
    assert (out[TYPES.index("noise")] == 2).all()                         # uniform type -> image bin
    assert (out[TYPES.index("jpeg")] == -1).all() and (out[TYPES.index("rain")] == 0).all()


def test_decoder_features_equal_dcpt_hook_outputs():
    net = NAFNet(**SMALL).eval()
    x = torch.rand(1, 3, 64, 64)
    hooked = []
    hooks = [m.register_forward_hook(lambda m, i, o: hooked.append(o)) for n, m in net.named_modules()
             if "decoder" in n and n.count(".") == 1]                     # DCPTModel's hook rule
    with torch.no_grad():
        net(x, hook=True)
        for h in hooks:
            h.remove()
        ours = net(x, return_decoder_features=True)
    assert len(ours) == len(hooked) == 4
    assert all(torch.equal(a, b) for a, b in zip(ours, hooked[::-1]))    # DCPT reverses: fine -> coarse


def test_head_shapes_slim_and_exact():
    feats = [torch.rand(2, c, 64 // 2 ** i, 64 // 2 ** i) for i, c in enumerate([8, 16, 32, 64])]
    for kw in [dict(width=16, bottleneck_mult=1.0, last_stage=False), dict(width=None, bottleneck_mult=2.0, last_stage=True)]:
        head = DecoderTapSeverityHead(feature_dims=[8, 16, 32, 64], num_types=10, num_bins=4, **kw)
        m, g = head(feats)
        assert m.shape == (2, 10, 4, 8, 8) and g.shape == (2, 10, 4)


def test_stage3_variants_start_identical_to_stage2_network():
    base = NAFNet(**SMALL).eval()
    x = torch.rand(2, 3, 128, 128)
    cond, glob = torch.rand(2, 29, 16, 16), torch.rand(2, 28)
    with torch.no_grad():
        ref = base(x)
    variants = [dict(condition="global"), dict(condition="spatial"),
                dict(condition="spatial", experts="hier"), dict(condition="spatial", experts="flat"),
                dict(condition="spatial", experts="flat", router="uniform"),
                dict(condition="global", experts="hier", router_source="global")]
    for kw in variants:
        net = SpatialConditionedNAFNet(**SMALL, embed_dim=16, **kw).eval()
        missing, unexpected = net.load_state_dict(base.state_dict(), strict=False)
        assert not unexpected
        with torch.no_grad():
            out, aux = net(x, cond, glob, return_aux=True)
        assert torch.allclose(out, ref, atol=1e-6), kw
        assert torch.isfinite(aux["balance"])


def test_stage3_full_image_padding_and_training_step():
    net = SpatialConditionedNAFNet(**SMALL, embed_dim=16, condition="spatial", experts="hier")
    with torch.no_grad():
        out = net.eval()(torch.rand(1, 3, 90, 135), torch.rand(1, 29, 12, 17), torch.rand(1, 28))
    assert out.shape == (1, 3, 90, 135)
    net.train()
    opt = torch.optim.AdamW(net.parameters(), 1e-3)
    x, y = torch.rand(2, 3, 128, 128), torch.rand(2, 3, 128, 128)
    for _ in range(2):
        out, aux = net(x, torch.rand(2, 29, 16, 16), torch.rand(2, 28), return_aux=True)
        loss = (out - y).abs().mean() + 0.01 * aux["balance"]
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert net.sft[1].weight.abs().sum() > 0 and net.experts[0].up.weight.abs().sum() > 0


# ----------------------------------------------------------------------------- Restormer arm
TINY_R = dict(inp_channels=3, out_channels=3, dim=8, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1,
              heads=[1, 1, 1, 1], ffn_expansion_factor=2.0, bias=False, LayerNorm_type="WithBias",
              dual_pixel_task=False, scale=1, window_size=8)


def test_restormer_decoder_features_equal_dcpt_hook_outputs():
    from basicsr.archs.feature_tap_restormer_arch import FeatureTapRestormer
    from basicsr.archs.restormer_arch import Restormer
    net = FeatureTapRestormer(**TINY_R).eval()
    x = torch.rand(1, 3, 64, 64)
    hooked = []
    hooks = [m.register_forward_hook(lambda m, i, o: hooked.append(o)) for n, m in net.named_modules()
             if "decoder_level" in n and n.count(".") == 1]               # DCPT Restormer: hook_names decoder_level
    with torch.no_grad():
        Restormer.forward(net, x, hook=True)
        for h in hooks:
            h.remove()
        ours = net(x, return_decoder_features=True)
    assert len(ours) == len(hooked) == 3
    assert all(torch.equal(a, b) for a, b in zip(ours, hooked[::-1]))
    assert [f.shape[1] for f in ours] == [16, 16, 32] and ours[2].shape[-1] == 16   # 2d@H, 2d@H/2, 4d@H/4


def test_restormer_head_map_at_stride_8():
    feats = [torch.rand(2, 16, 64, 64), torch.rand(2, 16, 32, 32), torch.rand(2, 32, 16, 16)]
    for kw in [dict(width=16, last_stage=False), dict(width=None, bottleneck_mult=2.0, last_stage=True)]:
        head = DecoderTapSeverityHead(feature_dims=[16, 16, 32], map_level="after_down", num_types=10, **kw)
        m, g = head(feats)
        assert m.shape == (2, 10, 4, 8, 8) and g.shape == (2, 10, 4)
        assert all(p.grad is None for p in head.parameters())
        (m.sum() + g.sum()).backward()
        assert all(p.grad is not None for p in head.parameters()), "unused head parameters (breaks DDP)"


def test_restormer_stage3_variants_start_identical_and_train():
    from basicsr.archs.feature_tap_restormer_arch import FeatureTapRestormer
    base = FeatureTapRestormer(**TINY_R).eval()
    x = torch.rand(2, 3, 128, 128)
    cond, glob = torch.rand(2, 29, 16, 16), torch.rand(2, 28)
    with torch.no_grad():
        ref = base(x)
    for kw in [dict(condition="global"), dict(condition="spatial"), dict(condition="spatial", experts="hier"),
               dict(condition="spatial", experts="hier", router="uniform")]:
        net = SpatialConditionedRestormer(**TINY_R, embed_dim=16, **kw).eval()
        _, unexpected = net.load_state_dict(base.state_dict(), strict=False)
        assert not unexpected
        with torch.no_grad():
            out, aux = net(x, cond, glob, return_aux=True)
        assert torch.allclose(out, ref, atol=1e-6), kw
    net = SpatialConditionedRestormer(**TINY_R, embed_dim=16, condition="spatial", experts="hier").train()
    opt = torch.optim.AdamW(net.parameters(), 1e-3)
    for _ in range(2):
        out, aux = net(x, cond, glob, return_aux=True)
        loss = (out - x).abs().mean() + 0.01 * aux["balance"]
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert all(p.grad is not None for p in net.parameters()), "unused parameters (breaks DDP)"
    with torch.no_grad():
        assert net.eval()(torch.rand(1, 3, 90, 135), torch.rand(1, 29, 12, 17), torch.rand(1, 28)).shape == (1, 3, 90, 135)


def test_encoder_tap_features_and_head():
    from basicsr.archs.decoder_tap_severity_head_arch import tap_features
    from basicsr.archs.feature_tap_restormer_arch import FeatureTapRestormer
    net = FeatureTapRestormer(**TINY_R).eval()
    with torch.no_grad():
        feats = tap_features(net, torch.rand(2, 3, 64, 64), "encoder")
    assert [f.shape[1] for f in feats] == [8, 16, 32, 64] and [f.shape[-1] for f in feats] == [64, 32, 16, 8]
    head = DecoderTapSeverityHead(feature_dims=[8, 16, 32, 64], width=16, map_level="last", num_types=10)
    m, g = head(feats)
    assert m.shape == (2, 10, 4, 8, 8) and g.shape == (2, 10, 4)
    (m.sum() + g.sum()).backward()
    assert all(p.grad is not None for p in head.parameters()), "unused head parameters (breaks DDP)"
