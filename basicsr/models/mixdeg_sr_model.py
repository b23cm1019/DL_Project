"""SRModel for the mixed-degradation baselines (Restormer / NAFNet / PromptIR trained on the same rendered data).

Same training step as basicsr SRModel (pixel_opt loss, grad clip, EMA), plus the switches our own Stage 3
(SeverityFullFinetuneModel) uses, so every method runs under the same numerics:
  train.amp: bf16       bf16 autocast for the forward pass; loss, optimizer and EMA stay fp32
  train.compile: true   in-place torch.compile of the training copy (state_dict keys unchanged)
  train.accumulation_steps: N   gradient accumulation (smaller GPUs; same effective batch)
Validation: per-setting PSNR / SSIM (basicsr calculate_psnr / calculate_ssim, crop 0, RGB, as
scripts/evaluate_cdd11_full.py) of the EMA network on the whole validation image, reflect-padded to a multiple of 16.
"""
from collections import OrderedDict, defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from basicsr.archs import build_network
from basicsr.metrics.psnr_ssim import calculate_psnr, calculate_ssim
from basicsr.utils import get_root_logger
from basicsr.utils.registry import MODEL_REGISTRY

from .base_model import BaseModel
from .sr_model import SRModel


def pad16(image):
    h, w = image.shape[-2:]
    ph, pw = (-h) % 16, (-w) % 16
    return (F.pad(image, (0, pw, 0, ph), mode="reflect") if ph or pw else image), h, w


@MODEL_REGISTRY.register()
class MixdegSRModel(SRModel):
    def __init__(self, opt):
        BaseModel.__init__(self, opt)
        train_opt = opt.get("train", {}) if self.is_train else {}
        logger = get_root_logger()
        network = build_network(opt["network_g"])
        amp = train_opt.get("amp")
        if amp not in (None, False, "bf16"):
            raise ValueError(f"train.amp must be null or 'bf16', got {amp!r}")
        self.amp_bf16 = amp == "bf16"
        if train_opt.get("compile", False):
            network.compile()
            logger.info("torch.compile enabled (in place) for the training network.")
        self.net_g = self.model_to_device(network)
        logger.info(f"network_g {opt['network_g']['type']}: "
                    f"{sum(p.numel() for p in network.parameters()) / 1e6:.2f}M parameters; bf16={self.amp_bf16}")
        self.grad_clip = opt.get("grad_clip", 0)
        path = opt["path"]
        if path.get("pretrain_network_g"):
            self.load_network(self.net_g, path["pretrain_network_g"], path.get("strict_load_g", True),
                              path.get("param_key_g", "params"))
        if self.is_train:
            self.init_training_settings()

    def optimize_parameters(self, current_iter, accumulation_index=0, accumulation_steps=1):
        if accumulation_index == 0:
            self.optimizer_g.zero_grad(set_to_none=True)
        with self.gradient_accumulation_context([self.net_g], accumulation_index, accumulation_steps):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp_bf16):
                self.output = self.net_g(self.lq)
            self.output = self.output.float()
            l_pix = self.cri_pix(self.output, self.gt)
            (l_pix / accumulation_steps).backward()
        if accumulation_index + 1 == accumulation_steps:
            if self.grad_clip:
                torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), self.grad_clip)
            self.optimizer_g.step()
            if self.ema_decay > 0:
                self.model_ema(decay=self.ema_decay)
        self.accumulate_loss_dict(OrderedDict(l_pix=l_pix), accumulation_index, accumulation_steps)

    def model_ema(self, decay=0.999):
        # Same update as BaseModel.model_ema (mul_ then add_), batched (as SeverityFullFinetuneModel.model_ema).
        if decay == 0:
            return super().model_ema(0)
        if not hasattr(self, "_ema_pairs"):
            source = dict(self.get_bare_model(self.net_g).named_parameters())
            ema = list(self.net_g_ema.named_parameters())
            self._ema_pairs = ([p.data for _, p in ema], [source[k].data for k, _ in ema])
        ema_params, source_params = self._ema_pairs
        torch._foreach_mul_(ema_params, decay)
        torch._foreach_add_(ema_params, source_params, alpha=1 - decay)

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img=False, clamp=True):
        net = self.net_g_ema if hasattr(self, "net_g_ema") else self.get_bare_model(self.net_g)
        was_training = net.training
        net.eval()
        psnr, ssim = defaultdict(list), defaultdict(list)
        with torch.inference_mode():
            for data in dataloader:
                lq = data["lq"].to(self.device)
                padded, h, w = pad16(lq)
                output = net(padded)[..., :h, :w].clamp(0, 1).float().cpu().numpy()
                gt = data["gt"].clamp(0, 1).float().numpy()
                for i, setting in enumerate(data["setting"]):
                    psnr[setting].append(calculate_psnr(output[i:i + 1], gt[i:i + 1], 0))
                    ssim[setting].append(calculate_ssim(output[i:i + 1], gt[i:i + 1], 0))
        if was_training:
            net.train()
        rows = []
        for setting in sorted(psnr):
            p, s = float(np.mean(psnr[setting])), float(np.mean(ssim[setting]))
            rows.append(f"{setting}={p:.2f}/{s:.4f}")
            if tb_logger:
                tb_logger.add_scalar(f"psnr/{setting}", p, current_iter)
                tb_logger.add_scalar(f"ssim/{setting}", s, current_iter)
        mean_p = float(np.mean([np.mean(v) for v in psnr.values()]))
        mean_s = float(np.mean([np.mean(v) for v in ssim.values()]))
        if tb_logger:
            tb_logger.add_scalar("psnr/mean", mean_p, current_iter)
        get_root_logger().info(f"Validation {dataloader.dataset.opt.get('name', '')} @ {current_iter}: "
                               f"mean {mean_p:.2f}/{mean_s:.4f} | " + " ".join(rows))
