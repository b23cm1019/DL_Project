"""Stage 3b: full fine-tuning of the severity-conditioned restoration copy.

The frozen analysis copy (Stage-2 trunk + extractor) is *not* part of this
model: its full-image logits are cached by scripts/cache_severity_full_conditions.py,
so restoration gradients can never reach it.

Loss:  L = L1(y_hat, y) + fft_weight * L1(|FFT(y_hat)|, |FFT(y)|) + kl_weight * KL(p_hat || q)
           [+ fft_local_weight * fft_local_highband_l1(y_hat, y)   (arm F, default off)]
       (FFT uses norm="ortho"; default weights 1.0 and 0.01 in the Stage 3b YAML)
Training protocol matches the DCPT reproduction: AdamW, grad clip 0.01, EMA 0.999.
"""
import json
import math
import os
from collections import OrderedDict, defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from basicsr.archs import build_network
from basicsr.metrics.psnr_ssim import calculate_psnr, calculate_ssim
from basicsr.models.base_model import BaseModel
from basicsr.utils import get_root_logger
from basicsr.utils.registry import MODEL_REGISTRY

_CONDITION_PREFIXES = ("calibrator", "null_logits", "gate_logit", "condition_projector",
                       "middle_film", "decoder_film", "skip_film", "map_film", "colour_head", "photo_")
_ENCODER_PREFIXES = ("intro", "encoders", "downs", "middle_blks")


def fft_amplitude_l1(output, target):
    return F.l1_loss(torch.fft.rfft2(output.float(), norm="ortho").abs(),
                     torch.fft.rfft2(target.float(), norm="ortho").abs())


def collapse_severity(logits, bin_dim=-1):
    """Ablation A1 (type-only condition): keep each type's absent / present split, remove the severity information.

    Bin 0 = absent; bins 1..K-1 = severities. Returns log-probabilities [log p0, log((1 - p0) / (K - 1)) x (K - 1)]
    along `bin_dim`, computed exactly in log space (softmax of the result gives the collapsed distribution, so the
    calibrator / projector see a valid condition). Works for image logits [B, T, K] (bin_dim -1) and map logits
    [B, T, K, h, w] (bin_dim 2). fp32 output."""
    z = logits.float()
    num_bins = z.shape[bin_dim]
    lse = torch.logsumexp(z, dim=bin_dim, keepdim=True)
    log_absent = z.narrow(bin_dim, 0, 1) - lse
    log_present = torch.logsumexp(z.narrow(bin_dim, 1, num_bins - 1), dim=bin_dim, keepdim=True) - lse
    log_each = (log_present - math.log(num_bins - 1)).expand_as(z.narrow(bin_dim, 1, num_bins - 1))
    return torch.cat([log_absent, log_each], dim=bin_dim)


_LOCAL_FFT_CACHE = {}


def _local_fft_buffers(patch, cutoff, device):
    """2-D periodic Hann window (50 % overlap sums to 1) and the high-band mask r >= cutoff (cycles / px)."""
    key = (patch, float(cutoff), str(device))
    if key not in _LOCAL_FFT_CACHE:
        w = torch.hann_window(patch, periodic=True, dtype=torch.float32, device=device)
        f = torch.fft.fftfreq(patch, dtype=torch.float32, device=device)
        radius = torch.sqrt(f[:, None] ** 2 + f[None, :] ** 2)
        _LOCAL_FFT_CACHE[key] = (w[:, None] * w[None, :], radius >= cutoff)
    return _LOCAL_FFT_CACHE[key]


def fft_local_highband_l1(output, target, patch=32, cutoff=0.125):
    """Arm F: local, phase-aware, high-band frequency loss.

    Mean |FFT(w * e_patch)| over the high band (radius >= cutoff cycles / px; 1/8 = periods < 8 px, the
    'high' band of evaluate_cdd11_full.py --error_bands), over Hann-windowed patch x patch tiles of the error
    e = output - target with 50 % overlap (stride patch / 2). Because the FFT is linear, |FFT(out) - FFT(gt)| is
    the complex L1 of the two spectra, so amplitude AND phase errors count (an amplitude-only loss ignores noise
    or texture in the wrong place). The Hann window stops patch edges from leaking smooth tone errors into the
    high band; the windows of overlapping tiles sum to 1, and a reflect pad of patch / 2 gives every crop pixel
    the same total window weight. Computed in fp32."""
    e = output.float() - target.float()
    if e.shape[-2] < patch or e.shape[-1] < patch:
        raise ValueError(f"fft_local_highband_l1: input {tuple(e.shape[-2:])} smaller than patch {patch}")
    window, mask = _local_fft_buffers(patch, cutoff, e.device)
    half = patch // 2
    e = F.pad(e, (half, half, half, half), mode="reflect")
    b, c = e.shape[:2]
    tiles = F.unfold(e, kernel_size=patch, stride=half)                     # [B, C*p*p, L]
    tiles = tiles.view(b, c, patch, patch, -1).permute(0, 1, 4, 2, 3)        # [B, C, L, p, p]
    spectrum = torch.fft.fft2(tiles * window, norm="ortho")
    return spectrum.abs()[..., mask].mean()


@MODEL_REGISTRY.register()
class SeverityFullFinetuneModel(BaseModel):
    def __init__(self, opt):
        super().__init__(opt)
        network = build_network(opt["network_g"])
        # Stage 3a: freeze the trunk BEFORE the DDP wrap (DDP must not expect its grads).
        # Stage 3b (default): empty list -> everything trainable.
        frozen = tuple(opt.get("train", {}).get("frozen_prefixes", []) or []) if self.is_train else ()
        for name, parameter in network.named_parameters():
            parameter.requires_grad = not (frozen and name.startswith(frozen))
        # Opt-in training speed switches (all default off; checkpoints stay identical in format):
        #   train.fused_layernorm: true  -> Restormer LayerNorm as one F.layer_norm kernel (same math)
        #   train.compile: true          -> in-place torch.compile of the training copy (state_dict keys unchanged)
        #   train.amp: bf16              -> bf16 autocast for forward; losses, optimizer and EMA stay fp32
        train_opt = opt.get("train", {}) if self.is_train else {}
        logger = get_root_logger()
        if train_opt.get("fused_layernorm", False):
            from basicsr.archs.restormer_arch import enable_fused_layernorm
            logger.info(f"Fused LayerNorm enabled on {enable_fused_layernorm(network)} modules.")
        amp = train_opt.get("amp")
        if amp not in (None, False, "bf16"):
            raise ValueError(f"train.amp must be null or 'bf16', got {amp!r}")
        self.amp_bf16 = amp == "bf16"
        if self.amp_bf16:
            logger.info("bf16 autocast enabled for the training forward pass.")
        if train_opt.get("compile", False):
            network.compile()
            logger.info("torch.compile enabled (in place) for the training network.")
        self.net_g = self.model_to_device(network)
        path = opt["path"]
        if path.get("pretrain_network_g"):
            self.load_network(self.net_g, path["pretrain_network_g"],
                              path.get("strict_load_g", False), path.get("param_key_g", "params"))
        if self.is_train:
            self._init_training_settings()

    # ---------------------------------------------------------------- setup
    def _init_training_settings(self):
        train = self.opt["train"]
        self.net_g.train()
        self.grad_clip = self.opt.get("grad_clip", 0)
        self.fft_weight = train.get("fft_loss_weight", 0.0)
        # Arm F (default off): local phase-aware high-band loss, see fft_local_highband_l1
        self.fft_local_weight = train.get("fft_local_weight", 0.0)
        self.fft_local_patch = int(train.get("fft_local_patch", 32))
        self.fft_local_cutoff = float(train.get("fft_local_cutoff", 0.125))
        if self.fft_local_weight > 0:
            if self.fft_local_patch % 2:
                raise ValueError(f"fft_local_patch must be even (stride = patch / 2), got {self.fft_local_patch}")
            get_root_logger().info(
                f"Arm F local high-band FFT loss: weight {self.fft_local_weight}, patch {self.fft_local_patch}, "
                f"stride {self.fft_local_patch // 2}, Hann, cutoff {self.fft_local_cutoff} cycles/px")
        # Ablations (default off): A1 condition_collapse 'type_only' (severity bins collapsed, collapse_severity),
        # A2 drop_map (map logits not passed: image-vector FiLM only; needs find_unused_parameters: true)
        self.condition_collapse = train.get("condition_collapse")
        if self.condition_collapse not in (None, "type_only"):
            raise ValueError(f"condition_collapse must be null or 'type_only', got {self.condition_collapse!r}")
        self.drop_map = bool(train.get("drop_map", False))
        if self.condition_collapse or self.drop_map:
            get_root_logger().info(f"Ablation: condition_collapse={self.condition_collapse} drop_map={self.drop_map}")
        self.kl_weight = train.get("kl_loss_weight", 0.0)
        self.condition_dropout = train.get("condition_dropout", 0.0)
        self.condition_dropout_warmup = train.get("condition_dropout_warmup", 0)

        self.ema_decay = train.get("ema_decay", 0)
        if self.ema_decay > 0:
            self.net_g_ema = build_network(self.opt["network_g"]).to(self.device)
            load_path = self.opt["path"].get("pretrain_network_g")
            if load_path:
                # Falls back to "params" when the checkpoint has no EMA copy (Stage 3a).
                self.load_network(self.net_g_ema, load_path,
                                  self.opt["path"].get("strict_load_g", False), "params_ema")
            else:
                self.model_ema(0)
            self.net_g_ema.eval()

        optim = train["optim_g"].copy()
        optim_type, base_lr = optim.pop("type"), optim.pop("lr")
        encoder_prefixes = tuple(train.get("encoder_prefixes", _ENCODER_PREFIXES))
        groups = {"condition": [], "encoder": [], "decoder": []}
        frozen_count = 0
        for name, parameter in self.get_bare_model(self.net_g).named_parameters():
            if not parameter.requires_grad:  # frozen in __init__ (Stage 3a)
                frozen_count += parameter.numel()
                continue
            if name.startswith(_CONDITION_PREFIXES):
                groups["condition"].append(parameter)
            elif name.startswith(encoder_prefixes):
                groups["encoder"].append(parameter)
            else:
                groups["decoder"].append(parameter)
        multipliers = {"condition": train.get("condition_lr_mult", 1.0),
                       "encoder": train.get("encoder_lr_mult", 1.0), "decoder": 1.0}
        param_groups = [{"params": params, "lr": base_lr * multipliers[key], "name": key}
                        for key, params in groups.items() if params]
        logger = get_root_logger()
        logger.info(f"Stage 3 frozen parameters: {frozen_count / 1e6:.2f}M")
        for group in param_groups:
            count = sum(p.numel() for p in group["params"])
            logger.info(f"Stage 3b param group {group['name']}: {count / 1e6:.2f}M params, lr {group['lr']:.2e}")
        self.optimizer_g = self.get_optimizer(optim_type, param_groups, base_lr, **optim)
        self.optimizers.append(self.optimizer_g)
        self.setup_schedulers()

    # ---------------------------------------------------------------- training
    def feed_data(self, data):
        self.lq = data["lq"].to(self.device, non_blocking=True)
        self.gt = data["gt"].to(self.device, non_blocking=True)
        self.logits = data["logits"].to(self.device, non_blocking=True)
        # S1 (SeverityMapConditionedPairedDataset): cached map logits; absent for Plan B / S0 (no-op)
        self.map_logits = data["map_logits"].to(self.device, non_blocking=True) if "map_logits" in data else None
        # P1 (dataset image_stats: true): full-image colour statistics; absent otherwise (no-op)
        self.image_stats = data["image_stats"].to(self.device, non_blocking=True) if "image_stats" in data else None
        self.settings = data.get("setting")
        if self.drop_map:
            self.map_logits = None
        if self.condition_collapse == "type_only":
            self.logits = collapse_severity(self.logits, bin_dim=-1)
            if self.map_logits is not None:
                self.map_logits = collapse_severity(self.map_logits, bin_dim=2)

    def _map_kwargs(self):
        """Optional extra network inputs: S1's map logits, P1's full-image colour statistics."""
        extra = {}
        if self.map_logits is not None:
            extra["map_logits"] = self.map_logits
        if self.image_stats is not None:
            extra["image_stats"] = self.image_stats
        return extra

    def optimize_parameters(self, current_iter, accumulation_index=0, accumulation_steps=1):
        if accumulation_index == 0:
            self.optimizer_g.zero_grad(set_to_none=True)
        with self.gradient_accumulation_context(
            [self.net_g], accumulation_index, accumulation_steps
        ):
            keep = None
            if self.condition_dropout > 0:
                rate = self.condition_dropout
                if self.condition_dropout_warmup > 0:  # linear ramp from 0
                    rate *= min(1.0, current_iter / self.condition_dropout_warmup)
                keep = (torch.rand(self.lq.shape[0], device=self.device) >= rate).float()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp_bf16):
                self.output, condition = self.net_g(
                    self.lq, self.logits, condition_keep=keep, return_condition=True, **self._map_kwargs()
                )
            if self.amp_bf16:
                self.output = self.output.float()
                condition = {k: (v.float() if torch.is_tensor(v) else v) for k, v in condition.items()}

            l_pix = F.l1_loss(self.output, self.gt)
            loss_dict = OrderedDict(l_pix=l_pix)
            total = l_pix
            if self.fft_weight > 0:
                l_fft = fft_amplitude_l1(self.output, self.gt)
                total = total + self.fft_weight * l_fft
                loss_dict["l_fft"] = l_fft
            if self.fft_local_weight > 0:
                l_fft_local = fft_local_highband_l1(self.output, self.gt, self.fft_local_patch, self.fft_local_cutoff)
                total = total + self.fft_local_weight * l_fft_local
                loss_dict["l_fft_local"] = l_fft_local
            if condition["p_hat"] is not None:
                p_hat, q = condition["p_hat"], condition["q"]
                l_kl = (
                    p_hat
                    * (p_hat.clamp_min(1e-8).log() - q.clamp_min(1e-8).log())
                ).sum(-1).sum(-1).mean()
                if self.kl_weight > 0:
                    total = total + self.kl_weight * l_kl
                loss_dict["l_kl"] = l_kl
            if condition["gate"] is not None:
                loss_dict["gate"] = condition["gate"].mean().detach()
            loss_dict["l_total"] = total
            (total / accumulation_steps).backward()
        if accumulation_index + 1 == accumulation_steps:
            if self.grad_clip:
                torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), self.grad_clip)
            self.optimizer_g.step()
            if self.ema_decay > 0:
                self.model_ema(decay=self.ema_decay)
        self.accumulate_loss_dict(loss_dict, accumulation_index, accumulation_steps)

    def model_ema(self, decay=0.999):
        # Same update as BaseModel.model_ema (mul_ then add_), as two batched kernels
        # instead of one pair of kernel launches per parameter.
        if not hasattr(self, "_ema_pairs"):
            source = dict(self.get_bare_model(self.net_g).named_parameters())
            ema = list(self.net_g_ema.named_parameters())
            self._ema_pairs = ([p.data for _, p in ema], [source[k].data for k, _ in ema])
        ema_params, source_params = self._ema_pairs
        torch._foreach_mul_(ema_params, decay)
        torch._foreach_add_(ema_params, source_params, alpha=1 - decay)

    # ---------------------------------------------------------------- evaluation
    def _eval_net(self):
        return self.net_g_ema if hasattr(self, "net_g_ema") else self.get_bare_model(self.net_g)

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img=False, clamp=True):
        net = self._eval_net()
        was_training = net.training
        net.eval()
        psnr, ssim = defaultdict(list), defaultdict(list)
        per_image = []                          # val.dump_per_image: paired held-out curves (3D/5D recipe pilot)
        # Full images come in many sizes: with cudnn.benchmark every new size makes cuDNN build (nvrtc-compile) and
        # time all conv plans, minutes per size on Blackwell. Heuristic plans for validation; training crops keep it.
        benchmark = torch.backends.cudnn.benchmark
        torch.backends.cudnn.benchmark = False
        with torch.inference_mode():
            for data in dataloader:
                self.feed_data(data)
                output = net(self.lq, self.logits, **self._map_kwargs()).clamp(0, 1).float().cpu().numpy()
                gt = self.gt.clamp(0, 1).float().cpu().numpy()
                for i, setting in enumerate(self.settings):
                    psnr[setting].append(calculate_psnr(output[i:i + 1], gt[i:i + 1], 0))
                    ssim[setting].append(calculate_ssim(output[i:i + 1], gt[i:i + 1], 0))
                    per_image.append({"id": data["lq_path"][i], "setting": setting,
                                      "psnr": float(psnr[setting][-1]), "ssim": float(ssim[setting][-1])})
        torch.backends.cudnn.benchmark = benchmark
        if self.opt.get("val", {}).get("dump_per_image"):
            out_dir = os.path.join(self.opt["path"]["experiments_root"], "heldout")
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, f"{int(current_iter):07d}.json"), "w") as handle:
                json.dump({"iter": int(current_iter), "images": per_image}, handle)
        logger = get_root_logger()
        rows = []
        for setting in sorted(psnr):
            p, s = float(np.mean(psnr[setting])), float(np.mean(ssim[setting]))
            rows.append(f"{setting}={p:.2f}/{s:.4f}")
            if tb_logger:
                tb_logger.add_scalar(f"psnr/{setting}", p, current_iter)
                tb_logger.add_scalar(f"ssim/{setting}", s, current_iter)
        mean_p = float(np.mean([np.mean(v) for v in psnr.values()]))
        mean_s = float(np.mean([np.mean(v) for v in ssim.values()]))
        logger.info(f"Stage 3b validation @ {current_iter}: avg PSNR {mean_p:.3f} SSIM {mean_s:.4f} | "
                    + " ".join(rows))
        if tb_logger:
            tb_logger.add_scalar("psnr/avg", mean_p, current_iter)
            tb_logger.add_scalar("ssim/avg", mean_s, current_iter)
        if was_training:
            net.train()

    def dist_validation(self, *args, **kwargs):
        if self.opt.get("rank", 0) == 0:
            self.nondist_validation(*args, **kwargs)

    def save(self, epoch, current_iter):
        if hasattr(self, "net_g_ema"):
            self.save_network([self.net_g, self.net_g_ema], "net_g", current_iter,
                              param_key=["params", "params_ema"])
        else:
            self.save_network(self.net_g, "net_g", current_iter)
        self.save_training_state(epoch, current_iter)
