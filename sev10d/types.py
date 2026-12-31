"""Single source of truth for the Sev10D degradation universe.

Index order of TYPES is the order of every `severity_bins` / `label_mask` vector,
of the extractor's `num_types` axis, and of the Stage 3 condition.
"""
import itertools

TYPES = ("low", "haze", "rain", "snow", "noise", "motion", "defocus", "jpeg", "mosaic", "inpaint")
INDEX = {name: i for i, name in enumerate(TYPES)}
NUM_TYPES = len(TYPES)
NUM_BINS = 4                      # 0 absent, 1 mild, 2 medium, 3 severe

MIXABLE = ("low", "haze", "rain", "snow", "noise", "motion", "defocus", "jpeg")
SINGLE_ONLY = ("mosaic", "inpaint")
PRESENCE_ONLY = ("mosaic",)       # no ordinal scale: ordinal loss is masked
EXCLUSIVE = (frozenset({"rain", "snow"}), frozenset({"motion", "defocus"}))
WEATHER = frozenset({"haze", "rain", "snow"})
CAMERA = frozenset({"noise", "motion", "defocus", "jpeg"})

# Physical order: scene/atmosphere (CDD-11/OneRestore order) -> optics -> sensor -> compression -> overlay.
RENDER_ORDER = ("low", "rain", "snow", "haze", "motion", "defocus", "mosaic", "noise", "jpeg", "inpaint")

K_MAX = 5
K_SHARES = {1: 0.20, 2: 0.30, 3: 0.25, 4: 0.15, 5: 0.10}
SEVERE_CAP_K = 4                  # for k >= 4 at most SEVERE_CAP_MAX types at bin 3
SEVERE_CAP_MAX = 2

# CDD-11 only labels these four; the rest are unknown (masked) on CDD-11 samples.
CDD11_KNOWN = ("low", "haze", "rain", "snow")


def valid(mix):
    mix = frozenset(mix)
    if not mix or len(mix) > K_MAX:
        return False
    if mix & set(SINGLE_ONLY) and len(mix) > 1:
        return False
    return not any(pair <= mix for pair in EXCLUSIVE)


def all_mixes(types=None):
    """The 141 valid compositions, each as a tuple in RENDER_ORDER; with `types`, only mixes of those types."""
    pool = MIXABLE if types is None else tuple(t for t in MIXABLE if t in types)
    mixes = [tuple(t for t in RENDER_ORDER if t in combo)
             for k in range(1, K_MAX + 1) for combo in itertools.combinations(pool, k) if valid(combo)]
    mixes += [(t,) for t in SINGLE_ONLY if types is None or t in types]
    return mixes


# Per-benchmark Stage 1 / Stream B: each benchmark's analyzer only ever sees that benchmark's degradation types.
BENCHMARK_TYPES = {"aio3d": ("haze", "rain", "noise"), "aio5d": ("low", "haze", "rain", "noise", "motion"),
                   # mixed-degradation benchmark (UniRestorer pipeline, options/mixdeg): its 6 types, blur as defocus
                   "mixdeg": ("low", "haze", "rain", "snow", "noise", "defocus")}


def mix_name(mix):
    return "_".join(t for t in TYPES if t in mix)


def mask_vector(known):
    """1 where a type's label is known for this sample, 0 where it is unknown."""
    return [1 if t in known else 0 for t in TYPES]
