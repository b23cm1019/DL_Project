"""Sev10D Stage 1 / Stage 2 with dense (spatial) severity supervision on a configurable analysis tap.

`analysis_tap: decoder` (DCPT's hook point, default) or `analysis_tap: encoder` (encoder levels + latent:
no decoder pass in the analysis, ~2x cheaper analysis copy on Restormer).

Per iteration, exactly DCPT's two passes (DCPTModel.optimize_parameters):
  1. identity:  net_g(gt) -> gt                                  (L1, the DCPT reconstruction objective)
  2. analysis:  net_g(lq) through the WHOLE network; the decoder-level outputs (DCPT's hook point)
                -> DecoderTapSeverityHead -> map logits [B,T,K,h,w] + image logits [B,T,K]
Losses on the analysis pass (all ordinal over bins 1..3, bin 0 = absent, per-type averaged):
  image   : ordinal CDF loss on Stream B images (has_severity) + balanced presence BCE on known labels
  dense   : per-location presence BCE + local ordinal loss where `severity_map` is labelled (Stream B)
  weak    : top-k pooled map presence vs. image presence for samples without dense labels (Stream A, CDD-11)
Stage 2 differs only in data (CDD-11 + Stream B replay), learning rates and which parameters train
(`trainable_parameter_prefixes`; default all. With the encoder tap the decoder is frozen, as in the earlier
4-type Stage 2). Freezing is applied BEFORE the DDP wrap, so DDP never waits for frozen parameters.
"""
from collections import OrderedDict

import torch
import torch.nn.functional as F

from basicsr.archs import build_network
from basicsr.archs.decoder_tap_severity_head_arch import tap_features
from basicsr.losses import build_loss
from basicsr.models.severity_aware_dcpt_model import _SeverityDCPTBase
from basicsr.utils import get_root_logger
from basicsr.utils.registry import MODEL_REGISTRY


def _balanced_bce(prob, target, known):
    """Mean of positive-BCE and negative-BCE over known entries; prob/target/known same shape [N]."""
    parts = []
    pos, neg = known & (target >= 0.5), known & (target < 0.5)
    if pos.any():
        parts.append(F.binary_cross_entropy(prob[pos], target[pos]))
    if neg.any():
        parts.append(F.binary_cross_entropy(prob[neg], target[neg]))
    return torch.stack(parts).mean() if parts else None


def _ordinal_cdf(logits, bins):
    """logits [N, K], bins [N] in 1..K-1 -> squared CDF error over the severity bins (bin 0 excluded)."""
    cond = logits[:, 1:].softmax(-1).cumsum(-1)[:, :-1]
    target = (torch.arange(cond.shape[-1], device=logits.device)[None, :] >= (bins - 1)[:, None]).to(cond.dtype)
    return (cond - target).square().mean()


class _Sev10DAnalysis(_SeverityDCPTBase):
    def _build_analysis_networks(self, opt):
        net_g = build_network(opt["network_g"])
        prefixes = opt.get("trainable_parameter_prefixes")
        if prefixes and self.is_train:
            for name, parameter in net_g.named_parameters():
                parameter.requires_grad = name.startswith(tuple(prefixes))
            frozen = sum(p.numel() for p in net_g.parameters() if not p.requires_grad) / 1e6
            get_root_logger().info(f"Frozen backbone parameters: {frozen:.2f}M (trainable prefixes {list(prefixes)})")
        if opt.get("train", {}).get("fused_layernorm", False):      # speed only: same math (F.layer_norm, eps 1e-6)
            from basicsr.archs.restormer_arch import enable_fused_layernorm
            get_root_logger().info(f"Fused LayerNorm enabled on {enable_fused_layernorm(net_g)} modules.")
        self.net_g = self.model_to_device(net_g)
        self.net_extractor = self.model_to_device(build_network(opt["network_extractor"]))
        self.analysis_tap = opt.get("analysis_tap", "decoder")

    def feed_data(self, data):
        super().feed_data(data)
        self.severity_map = data["severity_map"].to(self.device, non_blocking=True) if "severity_map" in data else None
        self.has_map = data["has_map"].to(self.device, non_blocking=True).bool() if "has_map" in data else None

    # ------------------------------------------------------------------ analysis pass
    def _analysis(self, image):
        """Backbone on `image` (padded to a multiple of 16), analysis taps -> head.
        Returns (map_logits cropped to ceil(H/8) x ceil(W/8), image_logits)."""
        h, w = image.shape[-2:]
        ph, pw = (-h) % 16, (-w) % 16
        if ph or pw:
            image = F.pad(image, (0, pw, 0, ph), mode="reflect")
        map_logits, image_logits = self.net_extractor(tap_features(self.net_g, image, self.analysis_tap))
        return map_logits[..., :-(-h // 8), :-(-w // 8)], image_logits

    def _severity_logits(self, image):          # used by the inherited image-level validation
        return self._analysis(image)[1]

    # ------------------------------------------------------------------ losses
    def _dense_loss(self, map_logits):
        """Per-location presence (balanced BCE) + local ordinal severity on labelled cells."""
        if self.severity_map is None or self.has_map is None or not self.has_map.any():
            return map_logits.new_zeros(())
        logits = map_logits[self.has_map]                       # [n, T, K, h, w]
        target = self.severity_map[self.has_map]                # [n, T, h, w]
        logits = logits.permute(0, 3, 4, 1, 2).reshape(-1, logits.shape[1], logits.shape[2])   # [N, T, K]
        target = target.permute(0, 2, 3, 1).reshape(-1, target.shape[1])                       # [N, T]
        presence = 1.0 - logits.softmax(-1)[..., 0]
        terms = []
        presence_only = set(self.opt.get("train", {}).get("presence_only_types") or [])
        for t in range(logits.shape[1]):
            labelled = target[:, t] >= 0
            bce = _balanced_bce(presence[:, t].clamp(1e-6, 1 - 1e-6), (target[:, t] > 0).float(), labelled)
            parts = [] if bce is None else [bce]
            active = (target[:, t] > 0) & (target[:, t] <= 3)     # 4 = present, severity unknown (CDD-11 CutMix)
            if active.any() and t not in presence_only:
                parts.append(_ordinal_cdf(logits[active, t], target[active, t]))
            if parts:
                terms.append(torch.stack(parts).sum())
        return torch.stack(terms).mean() if terms else map_logits.new_zeros(())

    def _weak_map_loss(self, map_logits, topk_fraction=0.1):
        """Samples without dense labels: the mean of the top-k most-present cells must match image presence
        (multiple-instance pooling: a type present anywhere -> some cells present; absent -> none)."""
        no_map = (~self.has_map) if self.has_map is not None else torch.ones(
            map_logits.shape[0], dtype=torch.bool, device=map_logits.device)
        if not no_map.any():
            return map_logits.new_zeros(())
        presence = 1.0 - map_logits[no_map].softmax(2)[:, :, 0]          # [n, T, h, w]
        flat = presence.flatten(2)
        k = max(1, int(round(topk_fraction * flat.shape[-1])))
        pooled = flat.topk(k, dim=-1).values.mean(-1).clamp(1e-6, 1 - 1e-6)   # [n, T]
        labels, known = self.type_labels[no_map], self.label_mask[no_map] > 0.5
        terms = [loss for t in range(pooled.shape[1])
                 if (loss := _balanced_bce(pooled[:, t], labels[:, t], known[:, t])) is not None]
        return torch.stack(terms).mean() if terms else map_logits.new_zeros(())

    def _analysis_losses(self):
        map_logits, image_logits = self._analysis(self.lq)
        return OrderedDict(
            l_severity=self._per_type_ordinal_severity_loss(image_logits, self._ordinal_bins(), self.has_severity),
            l_type=self._per_type_balanced_type_loss(image_logits),
            l_dense=self._dense_loss(map_logits),
            l_weak=self._weak_map_loss(map_logits),
        )

    def _step(self, accumulation_index, accumulation_steps, weights):
        if accumulation_index == 0:
            self.optimizer_g.zero_grad(set_to_none=True)
            self.optimizer_extractor.zero_grad(set_to_none=True)
        with self.gradient_accumulation_context([self.net_g, self.net_extractor], accumulation_index,
                                                accumulation_steps):
            losses = OrderedDict(l_identity=self.cri_pix(self.net_g(self.gt), self.gt))   # DCPT identity pass
            losses.update(self._analysis_losses())
            total = sum(weights[k] * v for k, v in losses.items())
            (total / accumulation_steps).backward()
        if accumulation_index + 1 == accumulation_steps:
            self.optimizer_g.step()
            self.optimizer_extractor.step()
        losses["l_total"] = total
        self.accumulate_loss_dict(losses, accumulation_index, accumulation_steps)

    def _weights(self, severity_key):
        train = self.opt["train"]
        return {"l_identity": train.get("identity_loss_weight", 1.0),
                "l_severity": train.get(severity_key, 1.0),
                "l_type": train.get("type_loss_weight", 0.25),
                "l_dense": train.get("dense_loss_weight", 1.0),
                "l_weak": train.get("weak_map_loss_weight", 0.25)}

    def _setup_optimizers(self, train):
        generator, extractor = train["optim_g"].copy(), train["optim_extractor"].copy()
        self.optimizer_g = self.get_optimizer(generator.pop("type"),
                                              [p for p in self.net_g.parameters() if p.requires_grad], **generator)
        self.optimizer_extractor = self.get_optimizer(extractor.pop("type"), self.net_extractor.parameters(),
                                                      **extractor)
        self.optimizers.extend([self.optimizer_g, self.optimizer_extractor])

    # ------------------------------------------------------------------ validation
    def _validation_metrics(self, dataloader, current_iter, tb_logger):
        """Image-level and dense-map metrics in ONE pass over the validation set (same metrics as the
        image-level validation of _SeverityDCPTBase, plus per-cell presence F1 and local-bin accuracy)."""
        self.net_g.eval()
        self.net_extractor.eval()
        c = dict.fromkeys(["sev_ok", "sev_n", "sev_err", "tp", "fp", "fn", "exact", "n",
                           "m_tp", "m_fp", "m_fn", "m_ok", "m_n"], 0.0)
        # Full images of many sizes (held-out real pairs: OTS, GoPro 1280x720, LOL, ...): with cudnn.benchmark each new
        # size makes cuDNN compile and time every conv plan (minutes per size). Heuristic plans during validation.
        benchmark = torch.backends.cudnn.benchmark
        torch.backends.cudnn.benchmark = False
        with torch.inference_mode():
            for data in dataloader:
                self.feed_data(data)
                map_logits, logits = self._analysis(self.lq)
                pred = logits[..., 1:].argmax(dim=-1) + 1
                active = self.has_severity[:, None] & (self._ordinal_bins() > 0)
                if active.any():
                    c["sev_ok"] += (pred[active] == self.severity_bins[active]).sum().item()
                    c["sev_n"] += active.sum().item()
                    c["sev_err"] += (pred[active].float() - self.severity_bins[active].float()).abs().sum().item()
                types, target, known = self._type_probabilities(logits) >= 0.5, self.type_labels >= 0.5, self.label_mask > 0.5
                c["tp"] += (types & target & known).sum().item()
                c["fp"] += (types & ~target & known).sum().item()
                c["fn"] += (~types & target & known).sum().item()
                c["exact"] += ((types == target) | ~known).all(dim=1).sum().item()
                c["n"] += target.shape[0]
                if self.severity_map is not None and self.has_map is not None and self.has_map.any():
                    prob = map_logits.softmax(2)
                    present_pred, bin_pred = prob[:, :, 0] < 0.5, prob[:, :, 1:].argmax(2) + 1
                    tgt = self.severity_map
                    labelled, present = tgt >= 0, tgt > 0
                    c["m_tp"] += (present_pred & present).sum().item()
                    c["m_fp"] += (present_pred & ~present & labelled).sum().item()
                    c["m_fn"] += (~present_pred & present).sum().item()
                    binned = present & (tgt <= 3)                  # 4 = present, severity unknown
                    c["m_ok"] += (bin_pred[binned] == tgt[binned]).sum().item()
                    c["m_n"] += binned.sum().item()

        torch.backends.cudnn.benchmark = benchmark

        def f1(tp, fp, fn):
            precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            return 2 * precision * recall / max(precision + recall, 1e-12)

        metrics = {"severity_accuracy": c["sev_ok"] / max(c["sev_n"], 1),
                   "severity_mae": c["sev_err"] / max(c["sev_n"], 1),
                   "type_micro_f1": f1(c["tp"], c["fp"], c["fn"]),
                   "type_exact_match": c["exact"] / max(c["n"], 1)}
        if c["m_n"]:
            metrics.update(map_presence_f1=f1(c["m_tp"], c["m_fp"], c["m_fn"]),
                           map_local_bin_accuracy=c["m_ok"] / max(c["m_n"], 1))
        name = (getattr(dataloader.dataset, "opt", None) or {}).get("name", "val")   # several val_* sets per run
        get_root_logger().info(f"Sev10D validation [{name}] @ {current_iter}: "
                               + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        if tb_logger:
            for k, v in metrics.items():
                tb_logger.add_scalar(f"metrics/{name}/{k}", v, current_iter)
        self.net_g.train()
        self.net_extractor.train()

    def save(self, epoch, current_iter):
        self.save_analysis(epoch, current_iter)


@MODEL_REGISTRY.register()
class Sev10DPretrainModel(_Sev10DAnalysis):
    """Stage 1: DCPT identity + decoder-tap image/dense severity supervision (Stream A + Stream B)."""

    def __init__(self, opt):
        super().__init__(opt)
        self._build_analysis_networks(opt)
        self._load_analysis_networks(opt)
        if self.is_train:
            train = opt["train"]
            self.cri_pix = build_loss(train["pixel_opt"]).to(self.device)
            self._setup_optimizers(train)
            self.setup_schedulers()

    def optimize_parameters(self, current_iter, accumulation_index=0, accumulation_steps=1):
        self._step(accumulation_index, accumulation_steps, self._weights("severity_loss_weight"))


@MODEL_REGISTRY.register()
class Sev10DAdaptModel(Sev10DPretrainModel):
    """Stage 2: CDD-11 type adaptation + Stream B replay (dense labels on replay only).
    `trainable_parameter_prefixes` (backbone parameter names) limits what trains; default: everything."""

    def optimize_parameters(self, current_iter, accumulation_index=0, accumulation_steps=1):
        self._step(accumulation_index, accumulation_steps, self._weights("replay_severity_loss_weight"))
