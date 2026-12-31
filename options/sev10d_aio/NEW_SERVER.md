# Running on the new server: field Stage 2, and the 3D / 5D rebuild Stage 1 + Stage 2

Three jobs, one code checkout (this worktree, `DL_Project_aio`, branch `sev10d-aio-rebuild`):

| Job | What it trains | GPU time (96 GB class) | Design doc |
|---|---|---|---|
| **A. Field Stage 2** | CDD-11 Stage 2 analyzer with Stream B severity fields (severity localization) | ~19 h (50k updates) | `options/sev10d/FIELD_STAGE2.md` |
| **B3. 3D rebuild** | Stage 1 v2 (100k) → Stage 2 v2 (50k), 3D types and images only | ~30 h + ~19 h | `options/sev10d_aio/REBUILD_V2.md` |
| **B5. 5D rebuild** | same for 5D | ~30 h + ~19 h | same |

A, B3 and B5 are independent: with three GPUs they run in parallel. Within B, Stage 2 needs that benchmark's Stage 1.

**Run each job in ONE place only.** If a job runs here (new server), do not also submit its p24cs0203 job on the old
cluster (`p24_field_stage2.sh`, `p24_aio_corpus.sh`), and vice versa.

The fields worktree `DL_Project_field` is NOT needed: this worktree contains all its code, and a field shard rendered
with both checkouts is byte-identical (checked 2026-12-31). All rebuild changes keep v1 behaviour (v1 plan
byte-identical, 60/60 v1 renders pixel-identical).

---

## 0. Package the code (old cluster)

```bash
cd /csehome/p26cs0003/krish/projects && tar czf /scratch/p26cs0003/krish/DL_Project_aio_code.tgz \
  --exclude=.git --exclude=tb_logger --exclude=__pycache__ --exclude=experiments DL_Project_aio
```
On the new server, unpack it into its **own** folder. Do not reuse the checkout the Arm F ablation runs use there:
running jobs import code from their checkout, so changing files under them can crash them.

## 1. Data: what each job reads

All paths are relative to the old cluster's root `/scratch/p26cs0003/krish`. Keep the **same layout** under one root
`$K` on the new server, so one remap rule covers every path written inside configs and manifests.
Copy with `rsync -a`. Packs and assets must be byte-identical, because manifests store byte offsets into them.

| Path (under `/scratch/p26cs0003/krish/`) | Size | A | B3 | B5 |
|---|---|---|---|---|
| `sev10d_v1/assets/` (clean images, depth, light, snow masks) | 12 GB | ✔ | ✔ | ✔ |
| `sev10d_v1/data/manifests/` | 216 MB | ✔ | | |
| `sev10d_v1/data/packs/` (Stream B v1 images) | 43 GB | ✔ | | |
| `sev10d_v1/data/maps/` | 431 MB | ✔ | | |
| `sev10d_v1/calibration/severity_bins_v1_calibrated.yml` | 20 KB | ✔ | | |
| `sev10d_v1/calibration/severity_bins_v2_aio.yml` + `severity_bins_v2_aio_report.json` | 30 KB | | ✔ | ✔ |
| `sev10d_v1/sources/sources_v1.jsonl` | 6 MB | | ✔ | ✔ |
| `sev10d_v1/aio/` (Stream A, Stage 2 and held-out manifests) | 174 MB | | ✔ | ✔ |
| `datasets/CDD11/train/` | 21 GB | ✔ | | |
| `stage0_official_r4_improved/manifests/` | 13 MB | ✔ | | |
| `experiments/Sev10D_Stage1_Restormer_EncTap/models/net_{g,extractor}_latest.pth` | 102 MB | ✔ | | |
| `datasets/standard/OTS/` (clear + hazy) | 12 GB | | ✔ | ✔ |
| `datasets/standard/RainTrainL/` | 105 MB | | ✔ | ✔ |
| `datasets/standard/DFWB/BSD400/` and `DFWB/WED/` | 3.0 GB | | ✔ | ✔ |
| `datasets/standard/GoPro/train/` | 3.9 GB | | | ✔ |
| `datasets/standard/LOLv1/our485/` | 324 MB | | | ✔ |

**Written on the new server:**
- the field corpus, ~9 GB (`$K/sev10d_fields`);
- the v2 corpora, ~20 GB each (`$K/sev10d_aio_v2/aio{3d,5d}`);
- experiments, ~3 GB per Stage 1 and ~1.5 GB per Stage 2 (`$K/experiments`).

**Copy everything in one go** (run on the old cluster; replace `NEW:` with the new server's `user@host:` and `$K`):
```bash
cd /scratch/p26cs0003/krish && rsync -aR --info=progress2 \
  sev10d_v1/assets sev10d_v1/data/manifests sev10d_v1/data/packs sev10d_v1/data/maps \
  sev10d_v1/calibration/severity_bins_v1_calibrated.yml sev10d_v1/calibration/severity_bins_v2_aio.yml \
  sev10d_v1/calibration/severity_bins_v2_aio_report.json sev10d_v1/sources/sources_v1.jsonl sev10d_v1/aio \
  datasets/CDD11/train stage0_official_r4_improved/manifests \
  experiments/Sev10D_Stage1_Restormer_EncTap/models/net_g_latest.pth \
  experiments/Sev10D_Stage1_Restormer_EncTap/models/net_extractor_latest.pth \
  datasets/standard/OTS datasets/standard/RainTrainL datasets/standard/DFWB/BSD400 datasets/standard/DFWB/WED \
  datasets/standard/GoPro/train datasets/standard/LOLv1/our485 \
  NEW:$K/
```
If some of these already exist there from the earlier Arm F runs, `rsync` only fills in what is missing or different.
Drop the rows a job doesn't need if you run only that job.

**Fixed reference files.** Check these hashes on the new server (`sha256sum`) before anything else:
```
086a6f9226da2e535f70d86eadfb9eaa1adcb3747a70c005f18d2b78dc36221f  sev10d_v1/aio/heldout_v2.json
c4c068ef7fa07c3f04a55e5c0d9ac64e65fb88a97b1c148dc284ee433b67ad5f  sev10d_v1/calibration/severity_bins_v2_aio.yml
f79bc3a9ccf54f8d313a4dcd17d7c6405e6d1713d17d30477ed1b0e50bd95483  sev10d_v1/sources/sources_v1.jsonl
```
Row counts in `sev10d_v1/aio/` (`wc -l`): stage1_streamA_3d 66,852 · stage1_streamA_5d 69,201 · train_3d_dev 80,597 ·
train_5d_dev 82,960 · monitor_3d 100 · monitor_5d 140.
`heldout_v2.json` is the held-out set excluded from **every** rebuild stage. Never regenerate or edit it.

## 2. Environment (every shell on the new server)

```bash
K=/ihub/homedirs/sc_hrrs/krish/dataset          # root holding the copied tree (change if it moved)
W=<where you unpacked>/DL_Project_aio
ACT=<the activate script the Arm F arms use there>
export SEV10D_REMAP="/scratch/p26cs0003/krish=$K;/scratch/p24cs0203/sev10d_fields=$K/sev10d_fields;/scratch/p24cs0203/sev10d_aio_v2=$K/sev10d_aio_v2"
# Env wrapper for train.sh: the normal env, then THIS checkout first on the import path
cat > $W/../env_aio.sh <<EOF
source $ACT
export PYTHONPATH=$W
echo "[INFO] worktree import path: PYTHONPATH=\$PYTHONPATH"
EOF
export SEV10D_ENV=$W/../env_aio.sh SEV10D_REPO=$W
source $SEV10D_ENV; cd $W
```

**Why the wrapper matters.** On the old cluster the venv contains a `.pth` file that points `import basicsr` at the
**main** repo. A run started from a worktree then silently used the main repo's code: field training would run
**without** the field code, and nothing would crash. Check it:
```bash
python -c "import basicsr, sev10d, torch, cv2, yaml, numpy; print(basicsr.__file__); print(sev10d.__file__); print(torch.__version__, torch.cuda.is_available())"
```
Both paths must be inside `$W`. If they are not, do not start anything. `train.sh` re-sources `$SEV10D_ENV` itself.

**Remap.** `SEV10D_REMAP` rewrites every old-cluster prefix inside configs (train.sh makes a remapped copy) and inside
manifests when they are read. Script arguments such as `--root`, `--assets`, `--bins` and `--sources` are not
remapped, so always pass them explicitly with `$K/...` paths.

## 3. Input check (before any GPU time)

`train.sh` checks only that the manifest files exist. The function below also opens a sample of the rows of every
manifest and checks that each image file or pack they point to exists and is long enough for the stored byte offset.
Paste it into the shell:

```bash
check_inputs() {   # check_inputs <config.yml> [rows sampled per manifest, default 300]
python - "$1" "${2:-300}" <<'PY'
import json, os, random, sys, yaml
from sev10d.pack import remap, remap_text
cfg, n = sys.argv[1], int(sys.argv[2])
opt = yaml.safe_load(remap_text(open(cfg).read()))
bad, seen = [], {}
def need(p, size=0):
    p = remap(str(p))
    if p not in seen:
        seen[p] = os.path.getsize(p) if os.path.isfile(p) else -1
    if seen[p] < 0: bad.append(f"missing   {p}")
    elif seen[p] < size: bad.append(f"too short {p} ({seen[p]} < {size})")
for k, v in opt["path"].items():
    if k.startswith("pretrain_network") and v: need(v)
for name, d in opt["datasets"].items():
    for key in ("manifest", "map_manifest", "map_edges", "field_manifest"):
        if not d.get(key): continue
        p = remap(d[key]); need(p)
        if key == "map_edges" or not os.path.isfile(p): continue
        rows = open(p).read().splitlines(); random.seed(0)
        for line in random.sample(rows, min(n, len(rows))) + rows[-1:]:
            r = json.loads(line)
            for k, v in r.items():
                if isinstance(v, list) and len(v) == 3 and isinstance(v[0], str) and v[0].startswith("/"):
                    need(v[0], int(v[1]) + int(v[2]))
                elif isinstance(v, str) and v.startswith("/"):
                    s = k[:-5] if k.endswith("_pack") else None
                    need(v, int(r.get(f"{s}_offset", 0)) + int(r.get(f"{s}_nbytes", 0)) if s else 0)
        print(f"  {name}.{key}: {len(rows)} rows")
root = os.path.dirname(opt["path"]["experiments_root"].rstrip("/"))
os.makedirs(root, exist_ok=True)
print(f"  {len(seen)} files checked, experiments under {root}")
for b in sorted(set(bad))[:30]: print("  BAD", b)
sys.exit(f"FAIL: {len(set(bad))} problems") if bad else print("OK")
PY
}
```
Run it for every config you are about to train, after the corpus it reads has been rendered (steps A1 / B1).
It must end with `OK`.

---

## Job A: field Stage 2 (severity localization)

Config: `options/sev10d/stage2_cdd_restormer_enctap_cutmix_field.yml`.
- Same as the CutMix Stage 2 except that half of the Stream B draws are field patches.
- Init: v1 Stage 1 EncTap.
- Micro-batch 8 × accumulation 2, fp32, 50k updates.

**A1. Render the field corpus** (CPU only; about 8 patches/s per core):
```bash
F=$K/sev10d_fields; mkdir -p $F/logs
FA="--root $K/sev10d_v1 --bins $K/sev10d_v1/calibration/severity_bins_v1_calibrated.yml --out $F"
seq 0 47 | xargs -P 24 -I{} sh -c "OMP_NUM_THREADS=1 python scripts/sev10d/render_field_corpus.py $FA --shard-index {} --num-shards 48 > $F/logs/shard_{}.log 2>&1"
grep -l Traceback $F/logs/shard_*.log                                  # must print nothing
python scripts/sev10d/render_field_corpus.py $FA --num-shards 48 --finalize
python scripts/sev10d/render_field_corpus.py $FA --split train --preview 40   # open a few panels in $F
```
`--root` and `--bins` must be given: their defaults are old-cluster paths, and arguments are not remapped.

**A2. Checks:**
```bash
check_inputs options/sev10d/stage2_cdd_restormer_enctap_cutmix_field.yml
CONFIG=options/sev10d/stage2_cdd_restormer_enctap_cutmix_field.yml SEV10D_PORT=29757 SMOKE_ITERS=200 bash slurm/sev10d/train.sh
```
- In the smoke log, look for `[INFO] preflight ok`, `[INFO] worktree import path: PYTHONPATH=<your $W>` and finite losses.
- The smoke writes to `..._smoke`; delete that folder afterwards.
- Out of memory at 8 × 2: copy the config and set `batch_size_per_gpu: 4`, `stream_per_batch: {cdd11: 2, B: 2}`,
  `accumulation_steps: 4`. That is the same 16 samples per update.

**A3. Train:**
```bash
CONFIG=options/sev10d/stage2_cdd_restormer_enctap_cutmix_field.yml SEV10D_PORT=29757 AUTO_RESUME=1 \
  nohup bash slurm/sev10d/train.sh > $K/sev10d_fields/logs/train.log 2>&1 &
```
- Restarting the same command resumes from the last 10k state.
- Leave out `POST_CACHE`: Stage 3 waits for the go/no-go.
- Under Slurm, wrap the line in `sbatch -p <partition> --gres=gpu:1 -c 16 --mem=64G --wrap="..."`. The `#SBATCH` lines
  inside train.sh are for the old cluster's cn07, and `--wrap` ignores them.

**A4. Go/no-go evaluation (old cluster).**
1. Copy `$K/experiments/Sev10D_Stage2_CDD_Restormer_EncTap_CutMix_Field/models/net_{g,extractor}_latest.pth` to the
   same path under `/scratch/p26cs0003/krish/experiments/`.
2. Run `chmod -R a+rX` on that folder.
3. As p24cs0203:
   ```bash
   WEIGHTS=/scratch/p26cs0003/krish/experiments/Sev10D_Stage2_CDD_Restormer_EncTap_CutMix_Field/models \
   MODE=eval sbatch /scratch/p26cs0003/krish/chains/p24_field_stage2.sh
   ```
The results land next to the CutMix analyzer's, on the same test sets (the D9 criteria in FIELD_STAGE2.md).

---

## Job B: 3D / 5D rebuild, Stage 1 v2 and Stage 2 v2 (set `B=3d` or `B=5d`)

Configs:
- `options/sev10d_aio/stage1_restormer_enctap_aio${B}_v2.yml`: Stream A 8 + Stream B 8 per micro-batch, accumulation 2,
  crop 128, fp32, 100k updates, from scratch. Ports 29781 (3D) / 29782 (5D).
- `options/sev10d_aio/stage2_${B}_restormer_enctap_v2.yml`: train_${B}_dev (held-out removed) + Stream B replay,
  4 + 4 per micro-batch, accumulation 2, 50k updates, init from that Stage 1. Ports 29783 (3D) / 29784 (5D).

**B1. Render the benchmark's Stream B corpus** (CPU only; ~1–2 h on 24–30 cores, ~20 GB). This is the same procedure
as `chains/p24_aio_corpus.sh` on the old cluster:
```bash
B=3d   # or 5d
case $B in 3d) DS=bsd400,wed,ots; NT=40000 ;; 5d) DS=bsd400,wed,ots,gopro,lolv1; NT=50000 ;; esac
R=$K/sev10d_aio_v2/aio$B; NS=60; N=24; V1=$K/sev10d_v1
mkdir -p $R/calibration $R/logs
cp $V1/calibration/severity_bins_v2_aio.yml $V1/calibration/severity_bins_v2_aio_report.json $R/calibration/
A="--root $R --assets $V1/assets --bins $R/calibration/severity_bins_v2_aio.yml"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/sev10d/build_plan.py --root $R --sources $V1/sources/sources_v1.jsonl --exclude $V1/aio/heldout_v2.json \
  --types aio$B --datasets $DS --train $NT --val 3000 --max-mix-per-scene 8 --cap-web 15 --val-cap-web 15 > $R/logs/plan.log 2>&1
sha256sum $R/plans/train.jsonl $R/plans/val.jsonl          # must match the table below
seq 0 $((NS-1)) | xargs -P $N -I{} sh -c "python scripts/sev10d/render_plan.py $A --shard-index {} --num-shards $NS > $R/logs/render_{}.log 2>&1"
grep -l Traceback $R/logs/render_*.log                    # must print nothing
python scripts/sev10d/finalize_render.py --root $R --workers $N --card "Sev10D per-benchmark Stream B corpus (aio$B, v2); see REBUILD_V2.md" > $R/logs/finalize.log 2>&1
seq 0 $((NS-1)) | xargs -P $N -I{} sh -c "python scripts/sev10d/render_maps.py $A --shard-index {} --num-shards $NS > $R/logs/maps_{}.log 2>&1"
grep -l -E "Traceback|AssertionError" $R/logs/maps_*.log  # must print nothing (it also re-renders and compares pixels)
python scripts/sev10d/render_maps.py $A --finalize > $R/logs/maps_finalize.log 2>&1
wc -l $R/data/manifests/{train,val}.jsonl $R/data/maps/{train,val}.jsonl; du -sh $R
```
Each step can be re-run alone. To restart a step, delete its output first: `plans/`, `data/manifests` + `data/packs`,
or `data/maps`.

Expected values. A plan hash mismatch means the code or `sources_v1.jsonl` differs from the old cluster's: stop.

| | plan train sha256 | plan val sha256 | held-out scenes excluded (`plans/summary.json`) | records |
|---|---|---|---|---|
| 3d | `7388500ca0cacac941cb30eb349724b235474a00f8407e1a61ff123cfeab0b7b` | `64ff36294a0672805a3cb74dac259a24a8a889d8813f5105b36338343cd9b195` | 234 | 40,000 / 3,000 |
| 5d | `938cf093ac64b88ebcaa17c29ed89d389471b53cc0297c16c9d1ef19a4d06d84` | `4832b94f83cbb1317924ae417613ec7f667ff3fe7f59b2c65a0ec39b7eb825ed` | 262 | 50,000 / 3,000 |

`data/maps/map_edges.json` must list `"channels"`: haze, rain, noise for 3D; plus low and motion for 5D.

**Look at renders before training.** Write a few input/clean pairs as images and check them by eye:
```bash
python - $R <<'PY'
import json, sys, cv2, numpy as np
from pathlib import Path
from sev10d.pack import PackReader
root = Path(sys.argv[1]); out = root / "preview"; out.mkdir(exist_ok=True); r = PackReader(); seen = {}
for line in (root / "data/manifests/train.jsonl").open():
    m = json.loads(line)
    if m["composition"] not in seen and len(seen) < 32: seen[m["composition"]] = m
for name, m in seen.items():
    lq = r.read([m["image_pack"], m["image_offset"], m["image_nbytes"]]); gt = r.read(m["source_image"])
    stops = m["rendering_parameters"].get("low", {}).get("stops", 0)
    view = np.clip(lq ** 2.2 * 2 ** stops, 0, 1) ** (1 / 2.2)          # low light brightened back, viewing only
    cv2.imwrite(str(out / f"{name}_{m['plan_id']}.jpg"), (np.concatenate([gt, lq, view], 1)[:, :, ::-1] * 255).astype(np.uint8))
print(len(seen), "panels in", out)
PY
```
Each panel shows clean | degraded | (low light only) brightened back. Check that:
- rain is not white on dark scenes;
- haze does not brighten dark images;
- motion blur varies across the image;
- low light looks like LOL inputs.

**B2. Stage 1 v2:**
```bash
C1=options/sev10d_aio/stage1_restormer_enctap_aio${B}_v2.yml; P1=$([ $B = 3d ] && echo 29781 || echo 29782)
check_inputs $C1
CONFIG=$C1 SEV10D_PORT=$P1 SMOKE_ITERS=200 bash slurm/sev10d/train.sh      # then delete the *_smoke experiment folder
CONFIG=$C1 SEV10D_PORT=$P1 AUTO_RESUME=1 nohup bash slurm/sev10d/train.sh > $K/sev10d_aio_v2/stage1_$B.log 2>&1 &
```
- In the log: `Sampler: stream_mixed`.
- The validation sets print one line per spatial type. 3D must show no low or motion rows.
- Out of memory at 16 × 2: copy the config with `batch_size_per_gpu: 8`, `stream_per_batch: {A: 4, B: 4}`,
  `accumulation_steps: 4`.
- Done when `$K/experiments/Sev10D_Stage1_Restormer_EncTap_AIO${B^^}v2/models/net_{g,extractor}_latest.pth` exist.
  Those are written only at the end.

**B3. Stage 2 v2** (after that benchmark's Stage 1):
```bash
C2=options/sev10d_aio/stage2_${B}_restormer_enctap_v2.yml; P2=$([ $B = 3d ] && echo 29783 || echo 29784)
check_inputs $C2
CONFIG=$C2 SEV10D_PORT=$P2 SMOKE_ITERS=200 bash slurm/sev10d/train.sh
CONFIG=$C2 SEV10D_PORT=$P2 AUTO_RESUME=1 nohup bash slurm/sev10d/train.sh > $K/sev10d_aio_v2/stage2_$B.log 2>&1 &
```
- Out of memory: `batch_size_per_gpu: 4`, `stream_per_batch: {A: 2, B: 2}`, `accumulation_steps: 4`.
- Do not set `POST_CACHE`: the rebuild's Stage 3 cache is made separately (step B4).

**B4. After Stage 2 (decided later): Stage 3 cache and Stage 3.**
1. The cache uses `scripts/sev10d/cache_logits.py --train_manifest $K/sev10d_v1/aio/train_${B}.jsonl` on the FULL
   training list, so held-out rows get conditions too.
2. Then split it with
   `python scripts/sev10d/build_aio_manifests.py --root $K/sev10d_v1 --split_cache <cache dir> --bench $B`.
   That writes `train_dev.jsonl` (training) and `heldout.jsonl` (held-out curves).
3. Each cache is 16–18 GB.
4. The Stage 3 recipe is the one the 5D pilot on the old cluster is testing (`options/sev10d_aio/PILOT_5D.md`).
5. Copy the Stage 1 / Stage 2 `models/*_latest.pth` back to the old cluster if Stage 3 runs there.

---

## Rules while jobs run
- Don't edit files in `$W` while any job from it is training. Spawned data-loader and validation workers import the
  code again, and edited files can crash them. Make changes in another copy.
- Don't regenerate `heldout_v2.json`, the plans or the bins: the old cluster's pilot and these runs must share them.
- One place per job: skip the p24cs0203 jobs on the old cluster for whatever runs here.
