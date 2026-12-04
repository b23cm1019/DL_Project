# Proposed approach: what changes, why, and how

This note explains the changes to our 3-stage severity-aware restoration framework. It moves from the earlier 4-degradation version to the new 10-degradation (Sev10D) version.

---

## 1. The big picture

**Before**
```
Stage 1: pre-train             Stage 2: adapt              Stage 3: restore
┌──────────────────────┐      ┌────────────────────┐      ┌──────────────────────────────────┐
│ backbone + extractor │ ───► │ encoder + extractor│ ───► │ backbone + global FiLM           │
│ (reads ENCODER feats)│      │ on CDD-11          │      │ condition = 16 numbers / image   │
│ 1 severity / image   │      │ (decoder frozen)   │      │ + calibrator + gate + null cond. │
└──────────────────────┘      └────────────────────┘      └──────────────────────────────────┘
```

**Now**
```
Stage 1: pre-train             Stage 2: adapt              Stage 3: restore
┌──────────────────────┐      ┌────────────────────┐      ┌──────────────────────────────────┐
│ backbone + map head  │ ───► │ whole backbone +   │ ───► │ backbone + SPATIAL FiLM          │
│ (reads DECODER feats,│      │ map head on CDD-11 │      │ + spatial mixture of experts     │
│  exactly like DCPT)  │      │ + synthetic replay │      │ condition = severity MAP / image │
│ severity MAP / image │      └────────────────────┘      └──────────────────────────────────┘
└──────────────────────┘               │                                 ▲
                                       └── frozen copy ─► condition map ─┘
```

**The three ideas behind every change**
1. **Where.** Degradations differ across an image, for example thick haze far away and none nearby, or snow in one region only. One number per image cannot describe that, so the condition becomes a **map**.
2. **Which operation.** Dehazing, deraining and low-light enhancement need *different filters*, not the same filters rescaled. The restorer therefore gets **experts**, chosen per pixel from the condition.
3. **Fair comparison.** Everything that is not our contribution is kept **identical to DCPT**.

---

## 2. Degradation universe and data (unchanged since the data plan; recap)

- **10 degradations:** low light, haze, rain, snow, noise, motion blur, defocus blur, JPEG, mosaic, inpainting. Each image has 1 to 5 of them.
- **Severity:** each degradation has bins 1 (light), 2 (medium), 3 (heavy); bin 0 means absent. The bins are calibrated to match standard benchmark datasets.
- **Two data streams in pre-training:**
  - **Stream A:** DCPT's own real degraded/clean pairs (type labels only).
  - **Stream B:** our synthetic renders (exact type and severity labels; **new:** exact per-pixel maps).

---

## 3. Component 1: degradation analysis on DCPT's decoder features (Stage 1)

**What changes.** The severity estimator now reads the backbone's **decoder** features of the degraded image. This is exactly where DCPT's classifier reads. It also outputs a **map**, not only one prediction per image.

**Backbone: Restormer.** Its decoder has three levels. DCPT taps their outputs, with level 1 taken before the refinement blocks.

**Two variants are tested, because Restormer's decoder is expensive.**
- **EncTap (runs first):** the analysis reads the encoder levels and the latent (full, 1/2, 1/4, 1/8 scale) and never runs the decoder. In Stage 2 the decoder stays frozen. About 24% cheaper in total.
- **DecTap:** the DCPT-identical tap shown below.

Everything else (data, losses, Stage 3) is identical, so EncTap vs DecTap is a clean ablation of the tap.

```
degraded image ─► Restormer encoder ─► Restormer decoder ─┬─ level 3 (1/4 scale, 192 ch)
                                                          ├─ level 2 (1/2,  96 ch)
                                                          └─ level 1 (full, 96 ch)
                                                                   │
                     fuse fine → coarse (learned level weights, residual conv blocks, downsampling;
                     DCPT's final downsampling step brings the map to 1/8 scale)
                                                                   │
                                         ┌───────────────────────┴───────────────────────┐
                                         ▼                                               ▼
                         severity MAP  [10 types × 4 bins × H/8 × W/8]       image-level [10 types × 4 bins]
```

**What is predicted.** For every type t and location x, a distribution over 4 bins:

$$p_t(x) = \big(p_t^{0}(x),\, p_t^{1}(x),\, p_t^{2}(x),\, p_t^{3}(x)\big), \qquad \text{presence}_t(x) = 1 - p_t^{0}(x)$$

**Training.** Each iteration runs DCPT's two passes:
1. **Identity pass (unchanged from DCPT):** the clean image goes through the whole network and must reconstruct itself, with an L1 loss.
2. **Analysis pass:** the degraded image goes through the whole network, and its decoder features go to the head.

**Losses on the analysis pass:**

| Loss | What it teaches | Data |
|---|---|---|
| image-level severity (ordinal) | how strong each degradation is overall | Stream B |
| image-level presence | which degradations are present | all |
| **dense presence + local severity** (new) | where each degradation is, and how strong it is there | Stream B maps |
| **weak map loss** (new) | the map must "light up" somewhere if the type is present, and nowhere if absent | real data without maps |

The ordinal loss compares cumulative distributions, so predicting bin 3 for a true bin 1 costs more than predicting bin 2:

$$\mathcal{L}_{ord} = \sum_{k=1}^{2} \Big(\textstyle\sum_{j\le k} \hat q_j - \mathbb{1}[k \ge b]\Big)^2$$

Here $\hat q$ is the predicted distribution over severity bins 1–3 and $b$ is the true bin.

The weak map loss uses multiple-instance pooling: the average presence of the 10% most-present locations must match the image label.

**Why the decoder tap:**
- **Identical to DCPT**, so the comparison stays clean.
- In DCPT the decoder processes degraded images during pre-training. Our earlier version tapped the encoder, so our decoder only ever learned to copy clean images. Now the decoder learns from degraded images before restoration starts.
- Decoder features are multi-scale and reach full resolution, which suits a spatial map.

---

## 4. Component 2: dense severity supervision (new)

For every synthetic image we know exactly how each degradation was applied, so we can compute its **visible strength at every pixel**:

| Degradation | Per-pixel strength | Varies over the image? |
|---|---|---|
| haze | $1 - t(x)$, with transmission $t(x) = e^{-\beta\, d(x)}$ from scene depth | yes (depth) |
| low light | darkening factor of the illumination model | yes |
| rain | brightness of the streak layer | yes |
| snow | snow-mask opacity | yes |
| inpainting | the line mask (0 or 1) | yes |
| noise, motion, defocus, JPEG, mosaic | same everywhere in our synthesis | no: map = image bin |

**Occlusion.** If something is applied later on top of an earlier degradation (haze over rain, snow over rain), the earlier one becomes less visible. Its map is multiplied by what remains visible: $t(x)$ for haze, $1 - \text{mask}(x)$ for snow and inpainting.

**From strength to a label in each 8×8 cell:**
- **Absent** if the strength is very small; **uncertain** (ignored) in a narrow band; **present** above it.
- A present cell gets a **local severity bin**. Its strength is compared against typical strengths of bin-1, bin-2 and bin-3 images, measured on the whole synthetic set. So a distant, thickly hazed region of a "light haze" image can be labelled heavier locally.

**Why this matters.** Other methods that predict degradation maps (e.g. UniRestorer++) paste different degradations into different patches, so each pixel has only one label. Our maps come from the real rendering, so a single pixel can carry **several overlapping degradations, each with its own severity**. That overlap is exactly the interaction case we want the network to learn.

---

## 5. Component 3: adaptation to the target benchmark (Stage 2)

```
batch = 8 CDD-11 train images (type labels only, weak map loss)
      + 8 synthetic replay images (full image-level + dense labels)
            │
            ▼
whole backbone + map head trained (small learning rate), identity loss kept
            │
            ├──► frozen copy  = the "analysis network" used to compute conditions
            └──► same weights = starting point of every Stage 3 restorer
```

- **What changes:** the whole backbone now adapts, because the decoder is part of the analysis path. Previously the decoder was frozen.
- **Data separation:** CDD-11 is seen for the first time here, and only its training split. Checkpoint monitoring uses scenes carved out of the training split, never the test set.

---

## 6. Component 4: the condition sent to the restorer

**One frozen pass per full image** (before Stage 3 training) produces:
- a **condition map** with 29 channels at 1/8 resolution:
  - for the 9 types with severity: $p_t^{1}(x), p_t^{2}(x), p_t^{3}(x)$ (27 channels);
  - for mosaic (presence only): $1 - p^0(x)$ (1 channel);
  - an **uncertainty** channel: average normalised entropy (1 channel);
- a **global vector** with the same 28 values for the whole image.

**Why 28 + 1 channels and not 40 (and why not "only the present types")**
- The "absent" probability is redundant: $p^0 = 1 - p^1 - p^2 - p^3$.
- Since $p^k = \text{presence} \times p(k \mid \text{present})$, **an absent type automatically contributes about zero** on all its channels. This is the "pass only present degradations" idea, done softly.
- A hard list of present types would flip abruptly at 50% confidence, and a missed degradation could never be recovered.

---

## 7. Component 5: the restorer (Stage 3)

```
condition map (29 ch, H/8) ──► condition encoder (1×1, 3×3, 3×3 convs) ──┐
global vector (28) ─────────► small MLP ─────────────────────────────────┴─(+)─► Z(x)  (64-dim per location)

degraded image ─► Restormer encoder ─► latent ─► [SFT] ─► decoder L3 ─► [SFT][MoE] ─► L2 ─► [SFT][MoE] ─► L1 ─► [SFT][MoE] ─► refinement ─► [SFT][MoE] ─► restored image
                                                   ▲                         ▲                    ▲                    ▲                            ▲
                                                   └──────────────────── Z(x), resized to each stage ────────────────────────────────────────────────┘
```

**Spatial FiLM (SFT): "how much"**

$$x \leftarrow x \odot \big(1 + \gamma(Z(x))\big) + \beta(Z(x))$$

The scale $\gamma$ and shift $\beta$ are different at each pixel. They are applied at the latent (bottleneck) block and after each of the 4 decoder stages (levels 3, 2, 1 and refinement).

**Spatial mixture of experts: "which operation"**

At each decoder stage, 8 small experts each contain a 1×1 conv, a 3×3 depthwise conv, a GELU and a 1×1 conv. A router mixes them per pixel:

$$x \leftarrow x + \sum_{k=1}^{8} r_k(x)\, E_k(x)$$

**Two-level routing (granularity):** 4 coarse groups × 2 fine experts each.

$$r_{c,f}(x) = \underbrace{p(c \mid Z(x))}_{\text{which degradation family}} \cdot \underbrace{p(f \mid c, Z(x))}_{\text{which severity regime}}$$

- **When the analysis is confident**, routing is sharp: a specific expert.
- **When it is unsure about severity**, $p(f \mid c)$ spreads out and the result averages the fine experts, which acts as a coarser expert.
- This plays the role of UniRestorer's "granularity estimation", but without a separate estimator and computed **per pixel** rather than per image.
- A small load-balancing loss (weight 0.01) keeps all experts in use.

**How it captures interactions:**
- The condition encoder sees **all degradations at a location together**, so its nonlinear layers form joint codes such as "dark + thick haze + snow here".
- Its 3×3 convolutions add neighbourhood context.
- The router turns these joint codes into a choice of operation.

**Safe start.** All FiLM layers and expert outputs start at zero, so at step 0 the restorer is **exactly** the Stage 2 network. This is the same starting point DCPT fine-tuning uses.

**Cost of the restorer additions (Restormer):** about +0.33M parameters (+1.3%) and +3.8% compute.

---

## 8. What was removed, and why

The ablations were run on the earlier NAFNet version. Restormer uses the same conditioning design, so we expect the same conclusions, but they were not re-measured on Restormer. Setup: CDD-11, 100k iterations, full test set, compared per image against the full previous model.

| Removed / changed | Result when switched off | Conclusion |
|---|---|---|
| Calibrator | +0.03 dB (not significant) | it never moved from identity |
| Confidence gate | ±0.00 dB | it learned to stay ≈ 1 (always open) |
| Null condition | — | only used through the gate, so it had no effect |
| KL regulariser | **+0.06 dB** when removed | it held the calibrator still and slightly hurt |
| FiLM on skip connections | ±0.00 dB | not needed → FiLM at middle + decoder only |

What the same ablations **support keeping**:

| Component | Loss when removed |
|---|---|
| per-image condition | −0.83 dB |
| severity (not just type) | −0.12 dB |
| a frozen, separate analysis network | −0.69 dB |

---

## 9. Training on crops, testing on full images

- **Why crops.** CDD-11 images are 1080×720, about 47× a 128×128 crop. Training on full images would allow about 1 image per GPU step instead of 32 and about 47× more compute. It would also break the standard protocol (DCPT, NAFNet and Restormer all train on 128 crops).
- **The problem.** A condition computed from the full image describes pixels the crop doesn't contain. A condition computed from the crop differs from what is computed at test time.
- **The solution.** Compute the condition map **once on the full image**, as at test time. During training, **cut out the part of the map under the crop**, applying the same flips and rotations. Every training pixel receives exactly the condition it would receive at test time.

---

## 10. What stays identical to DCPT

| | |
|---|---|
| Backbone (Restormer, standard configuration) | identical |
| Pre-training identity pass | identical |
| Analysis feature tap | identical in the DecTap variant; EncTap reads encoder features instead (cheaper) |
| Pre-training optimiser, iterations, batch, crop size | identical |
| Fine-tuning recipe (750k iterations, AdamW, cosine LR, batch 32, 128 crops, gradient clipping, EMA, L1 loss, all training images, final checkpoint) | identical |
| Evaluation (full image, RGB) | identical |
| **Ours (intended differences):** synthetic Stream B, severity and dense losses, map head, Stage 2, condition + FiLM + experts | our contribution |
| **Disclosed:** Stage 2 adds a short CDD-11 adaptation before fine-tuning; the frozen analysis network roughly doubles inference compute | disclosed |

---

## 11. Experiments this round

One pre-training run (Stage 1 + Stage 2) is shared by all restorer variants. They all start from identical weights, use identical conditions and see identical training crops, so any difference comes from the component added.

```
E2: global condition + FiLM ──► E3: + spatial map (spatial FiLM) ──► E5: + spatial mixture of experts
    gain = per-image condition      gain = spatial information           gain = choice of operation
```

**Capacity control for E5 (included).** **E5-ctrl** uses the same experts with **fixed, equal routing weights** (1/8 at every pixel): identical size, compute and starting point, but no degradation-driven choice.
- If E5 beats E5-ctrl, the gain comes from **routing by the severity map**.
- If they tie, the gain comes from **extra parameters**, and the "strategy selection" claim would not hold.

---

## 12. Cost at a glance (Restormer, 512×512 input; FLOPs = 2 × multiply-adds)

| Model | Parameters at inference | Trained in fine-tuning | GFLOPs |
|---|---|---|---|
| DCPT (Restormer, one network) | 26.1M | 26.1M | 1,128 |
| Our previous version (encoder-tap analysis, global FiLM) | 45.1M | 26.5M | 1,510 |
| Ours E2, EncTap (global condition) | 44.8M | 26.2M | 1,578 |
| Ours E3, EncTap (+ spatial map) | 44.9M | 26.3M | 1,595 |
| **Ours E5, EncTap (+ spatial experts)** | **45.1M** | **26.5M** | **1,621** |
| Ours E2, DecTap | 52.2M | 26.2M | 2,077 |
| Ours E3, DecTap | 52.3M | 26.3M | 2,094 |
| Ours E5, DecTap | 52.4M | 26.5M | 2,120 |
| UniRestorer* | 26.1M active (339.3M stored) | 339.3M | 1,156 |
| UniRestorer++* | 176M | low-rank experts only | 1,255 |

\*From summaries of the papers; to be verified.

**EncTap vs our previous version:** +111 GFLOPs (+7%), from the map head (+69) and the restorer additions (+42).

**Where the +610 GFLOPs (E5 DecTap vs our previous version) comes from:**
- **+498** because the analysis network now runs Restormer's decoder (DCPT's tap). Restormer's decoder is heavy: 4 transformer blocks at full resolution in level 1.
- **+69** from the slim map head.
- **+42** from the restorer additions (spatial FiLM, condition encoder, experts).

Most of our compute is the frozen analysis network. Removing it (sharing one network) cost 0.69 dB in the ablations.

**Choice made: slim analysis head.** It has the same structure as DCPT's head with fewer channels (0.3–0.4M parameters). DCPT's exact head would add 7.5M parameters and about 612 GFLOPs.
