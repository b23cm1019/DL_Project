"""Stage 3 for Sev10D: full fine-tuning of SpatialConditionedNAFNet on cached condition maps.

Identical to SeverityFullFinetuneModel (the DCPT fine-tuning protocol: AdamW, grad clip, EMA,
cosine schedule, L1, optional bf16/compile, gradient accumulation, per-setting PSNR/SSIM) except:
  * inputs are (lq, cond_map, cond_global) instead of (lq, logits);
  * no calibrator / gate / null condition / KL term;
  * + balance_loss_weight * Switch load-balance term when the network has a learned router.
"""
from collections import OrderedDict, defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from basicsr.metrics.psnr_ssim import calculate_psnr, calculate_ssim
from basicsr.models.severity_full_finetune_model import SeverityFullFinetuneModel, fft_amplitude_l1
from basicsr.utils import get_root_logger
from basicsr.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register()
class SpatialConditionFinetuneModel(SeverityFullFinetuneModel):
    def feed_data(self, data):
        self.lq = data["lq"].to(self.device, non_blocking=True)
        self.gt = data["gt"].to(self.device, non_blocking=True)
        self.cond_map = data["cond_map"].to(self.device, non_blocking=True)
        self.cond_global = data["cond_global"].to(self.device, non_blocking=True)
        self.settings = data.get("setting")

    def optimize_parameters(self, current_iter, accumulation_index=0, accumulation_steps=1):
        if accumulation_index == 0:
            self.optimizer_g.zero_grad(set_to_none=True)
        balance_weight = self.opt["train"].get("balance_loss_weight", 0.0)
        with self.gradient_accumulation_context([self.net_g], accumulation_index, accumulation_steps):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp_bf16):
                self.output, aux = self.net_g(self.lq, self.cond_map, self.cond_global, return_aux=True)
            self.output = self.output.float()
            l_pix = F.l1_loss(self.output, self.gt)
            loss_dict = OrderedDict(l_pix=l_pix)
            total = l_pix
            if self.fft_weight > 0:
                l_fft = fft_amplitude_l1(self.output, self.gt)
                total = total + self.fft_weight * l_fft
                loss_dict["l_fft"] = l_fft
            balance = aux["balance"].float()
            if balance_weight > 0:
                total = total + balance_weight * balance
            loss_dict["l_balance"] = balance.detach()
            loss_dict["l_total"] = total
            (total / accumulation_steps).backward()
        if accumulation_index + 1 == accumulation_steps:
            if self.grad_clip:
                torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), self.grad_clip)
            self.optimizer_g.step()
            if self.ema_decay > 0:
                self.model_ema(decay=self.ema_decay)
        self.accumulate_loss_dict(loss_dict, accumulation_index, accumulation_steps)

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img=False, clamp=True):
        net = self._eval_net()
        was_training = net.training
        net.eval()
        psnr, ssim = defaultdict(list), defaultdict(list)
        with torch.inference_mode():
            for data in dataloader:
                self.feed_data(data)
                output = net(self.lq, self.cond_map, self.cond_global).clamp(0, 1).float().cpu().numpy()
                gt = self.gt.clamp(0, 1).float().cpu().numpy()
                for i, setting in enumerate(self.settings):
                    psnr[setting].append(calculate_psnr(output[i:i + 1], gt[i:i + 1], 0))
                    ssim[setting].append(calculate_ssim(output[i:i + 1], gt[i:i + 1], 0))
        rows = []
        for setting in sorted(psnr):
            p, s = float(np.mean(psnr[setting])), float(np.mean(ssim[setting]))
            rows.append(f"{setting}={p:.2f}/{s:.4f}")
            if tb_logger:
                tb_logger.add_scalar(f"psnr/{setting}", p, current_iter)
                tb_logger.add_scalar(f"ssim/{setting}", s, current_iter)
        mean_p = float(np.mean([np.mean(v) for v in psnr.values()]))
        mean_s = float(np.mean([np.mean(v) for v in ssim.values()]))
        get_root_logger().info(f"Stage 3 (monitor, train-split images) @ {current_iter}: avg PSNR {mean_p:.3f} "
                               f"SSIM {mean_s:.4f} | " + " ".join(rows))
        if tb_logger:
            tb_logger.add_scalar("psnr/avg", mean_p, current_iter)
            tb_logger.add_scalar("ssim/avg", mean_s, current_iter)
        if was_training:
            net.train()
