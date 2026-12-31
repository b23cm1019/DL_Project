"""Setting names of the mixed-degradation benchmark (Sev10D renderer, 6 types; options/mixdeg/README.md).

Sev10D type -> table label: low LL, haze H, rain R, snow S, noise N, defocus B ("blur").
A composite's name lists its labels in the order of UniRestorer's scenario names (LL, H, N, B, R, S);
a single degradation is named by its word (low, haze, rain, snow, noise, blur).
"""
TYPES6 = ("low", "haze", "rain", "snow", "noise", "defocus")
ABBR = {"low": "LL", "haze": "H", "noise": "N", "defocus": "B", "rain": "R", "snow": "S"}
WORD = {"low": "low", "haze": "haze", "rain": "rain", "snow": "snow", "noise": "noise", "defocus": "blur"}
NAME_ORDER = ("low", "haze", "noise", "defocus", "rain", "snow")

SINGLES = ("low", "haze", "rain", "snow", "noise", "blur")
COMPOSITES = ("H-R", "H-N", "H-N-R", "LL-H-N-R", "LL-H-N-S", "LL-H-N-B-R", "LL-H-N-B-S")
TEST_SETTINGS = SINGLES + COMPOSITES          # the 13 table columns, in order


def setting_name(types):
    types = set(types)
    if len(types) == 1:
        return WORD[next(iter(types))]
    return "-".join(ABBR[t] for t in NAME_ORDER if t in types)


def setting_types(name):
    """'H-N-R' -> ('haze', 'noise', 'rain'); 'blur' -> ('defocus',)."""
    words = {v: k for k, v in WORD.items()}
    if name in words:
        return (words[name],)
    labels = {v: k for k, v in ABBR.items()}
    return tuple(labels[p] for p in name.split("-"))
