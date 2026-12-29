"""把已归属单件的可见英文片段投影到目录字段。没有库存偏好、许可或写入。"""
from collections import defaultdict
from functools import lru_cache
import re


_TOKEN = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+(?:['’][^\W\d_]+)?|[^\s_]")
_UNITS = {alias: unit for unit, forms in {
    "in": "inch inches", "cm": "centimeter centimeters centimetre centimetres",
    "mm": "millimeter millimeters millimetre millimetres", "m": "meter meters metre metres",
    "kg": "kilogram kilograms", "g": "gram grams", "lb": "lbs pound pounds",
    "ft": "feet foot", "l": "liter liters litre litres", "ml": "milliliter milliliters millilitre millilitres",
    "oz": "ounce ounces", "gb": "gigabyte gigabytes", "tb": "terabyte terabytes",
    "mb": "megabyte megabytes", "mp": "megapixel megapixels",
    "h": "hour hours hr hrs", "min": "minute minutes mins", "w": "watts watt",
    "v": "volts volt", "%": "percent", "x": "times", "cup": "cups",
    "degree": "degrees °", "piece": "pieces", "bar": "bars",
}.items() for alias in forms.split()}
_FIELDS = {
    "screen size": ("screen", "display size", "display"),
    "storage type": ("storage", "storage medium"),
    "storage capacity": ("storage",), "battery life": ("battery",),
    "switch type": ("switches", "switch"), "backlight": ("backlighting", "back light"),
    "kit size": ("size",), "power source": ("power",),
    "armrests": ("arm rests", "armrest", "arm rest"),
    "armrest": ("arm rests", "armrests", "arm rest"),
    "backrest height": ("backrest", "back rest height", "back height"),
    "water resistance": ("water resistance rating", "water resistant"),
    "optical zoom": ("zoom",), "zoom": ("optical zoom",),
    "lens color": ("lens", "lenses"), "lens type": ("lens", "lenses"),
    "frame color": ("frame", "frames"), "frame material": ("frame", "frames"),
    "band material": ("band", "strap material"), "strap material": ("strap", "band material"),
    "frame size": ("frame", "size"), "room size": ("room", "size"),
    "cover type": ("cover",), "speed settings": ("speed", "speed setting"),
    "sensor type": ("sensor",), "weight range": ("weight",),
    "set type": ("type",), "color temperature": ("temperature",),
    "filter type": ("filter",), "stovetop compatibility": ("stovetop",),
    "output": ("output type",), "connectivity": ("connection",),
    "deck material": ("deck", "material"), "scent family": ("scent",),
    "difficulty level": ("difficulty",), "features": ("feature",),
}
_SIZE = {"s": "small", "m": "medium", "l": "large", "xl": "extra large", "xs": "extra small",
         "xxl": "extra extra large"}
_EQUIVALENT = {
    "wifi": "wi fi", "nonpolarized": "non polarized", "hardcover": "hard cover",
    "softcover": "soft cover", "hardshell": "hard shell", "softshell": "soft shell",
    "shutoff": "shut off", "highback": "high back",
}
_BOOL = ({"yes", "no"}, {"true", "false"})
# 没有笼统接受未知形容词、否定、条件、价格、数量或比较词。
_FILL = set("""
i i'd i'm we we'd my our me you it its the a an this that these those them one ones
would like want need prefer looking please thanks thank hello hi can could help
to into at in for on of as with is are be have has get exchange exchanging swap
replace replacement replacements change changing modify update make set and also just
still now new another option options feature features specifications specification
specs details preferences requirements requested item product version variant model
should specifically exactly following actually correction meant here there's here's
desired include including having come comes made type pair per
""".split()) | set(",.;:!=")
_BRIDGE = set("a an the is to be of in should as set : =".split())
_REST = re.compile(
    r"\b(?:(?:keep|leave|retain) )?(?:everything else|the rest|(?:all )?(?:the )?other "
    r"(?:details|specs|specifications|options|attributes|features)) "
    r"(?:(?:is|should|must|be|stay|stays|remain|remains|the) )*(?:same|unchanged)\b")


def _scan(s):
    """以客户原文索引为准。小数点、单位和否定词不能在去标点时消失。"""
    words, spans = [], []
    for m in _TOKEN.finditer(s):
        w = m[0].casefold().replace("’", "'").replace("×", "x").replace("colour", "color")
        numeric = words and words[-1][0].isdigit()
        if w in ('"', "″") and numeric and s[:m.start()].count('"') % 2 == 0:
            w = "in"
        elif w in ('"', "'", "“", "”", "‘", "(", ")", "*"):
            continue
        elif w in ("-", "‐", "‑", "–", "—"):
            if numeric and s[m.end():].lstrip()[:1].isdigit():
                w = "-"
            elif m.start() and s[m.start()-1].isalnum():
                continue
        if numeric:
            w = _UNITS.get(w, w)
        for token in _EQUIVALENT.get(w, w).split():
            words.append("gray" if token == "grey" else token)
            spans.append(m.span())
    return words, spans


@lru_cache(maxsize=2048)
def _phrase(s):
    return tuple(_scan(s)[0])


def _dictionary(base, variants):
    """先对整个可见目录建反向索引，碰撞时保留全部解释，包括停售规格。"""
    raw = defaultdict(set)
    if not base or not variants or len({_phrase(k) for k in base}) != len(base):
        raise ValueError("invalid fields")
    for row in [base, *(v["options"] for v in variants.values())]:
        if row.keys() != base.keys():
            raise ValueError("inconsistent fields")
        for k, v in row.items():
            if v is None or not _phrase(str(v)) or not _phrase(k):
                raise ValueError("empty catalog term")
            raw[k].add(str(v))
    labels, values, flags = defaultdict(set), defaultdict(set), {}
    for k, options in raw.items():
        name = _phrase(k)
        labels[name].add(k)
        for a in _FIELDS.get(" ".join(name), ()):
            labels[_phrase(a)].add(k)
        for v in options:
            form = _phrase(v)
            values[form].add((k, v))
            if "+" in form:
                values[tuple("and" if t == "+" else t for t in form)].add((k, v))
            if "size" in name:
                for short, long in _SIZE.items():
                    if form in ((short,), _phrase(long)):
                        values[(short,)].add((k, v))
                        values[_phrase(long)].add((k, v))
        lower = {v.casefold(): v for v in options}
        if len(lower) == len(options) and set(lower) in _BOOL:
            flags[k] = (lower.get("no", lower.get("false")), lower.get("yes", lower.get("true")))
        elif len(lower) == len(options) and "none" in lower:
            flags[k] = (lower["none"], None)
        elif name == ("water", "resistance") and "not resistant" in lower:
            flags[k] = (lower["not resistant"], None)
    return labels, values, flags


def _adjacent(words, start, end, before, after):
    a, b = start, end
    for phrase in before:
        p = phrase.split()
        if start >= len(p) and words[start-len(p):start] == p:
            a = start-len(p)
            break
    for phrase in after:
        p = phrase.split()
        if words[end:end+len(p)] == p:
            b = end+len(p)
            break
    return (a, b) if (a, b) != (start, end) else None


def extract(text, item, variants):
    """返回片段证据，unknown 或 conflicts 非空时上层必须继续澄清或停止。"""
    out = dict(fixed={}, keep=[], free=[], conflicts=[], unknown=[], evidence=[])
    base = item["options"]
    labels, values, flags = _dictionary(base, variants)
    words, spans = _scan(text)
    covered = set()
    claims, conflicts = defaultdict(set), set()

    def record(kind, start, end, key=None, value=None):
        a, b = spans[start][0], spans[end-1][1]
        out["evidence"].append(dict(kind=kind, key=key, value=value, start=a, end=b, text=text[a:b]))
        covered.update(range(start, end))
        if kind == "unknown":
            out["unknown"].append(text[a:b])
        elif kind in ("fixed", "keep", "free"):
            claims[key].add((kind, value))

    # “其余不变”由上层对最近一版方案解释，不能覆盖先前已表达的取值。
    joined = " ".join(words)
    for m in _REST.finditer(joined):
        i = joined[:m.start()].count(" ")
        record("keep_rest", i, i+len(m[0].split()))

    # 最长完整短语优先。键和值即使同形也不借库存消歧。
    fields, hits = [], []
    name = _phrase(item.get("name", ""))
    lengths = sorted({len(p) for p in labels.keys() | values.keys() | {name} if p}, reverse=True)
    for i in range(len(words)):
        if i in covered:
            continue
        for length in lengths:
            j = i+length
            if j > len(words) or any(t in covered for t in range(i, j)):
                continue
            phrase = tuple(words[i:j])
            if phrase == name:
                covered.update(range(i, j))
            elif phrase in labels and phrase in values:
                conflicts.update(labels[phrase] | {k for k, _ in values[phrase]})
                record("ambiguous", i, j)
            elif phrase in labels:
                fields.append((i, j, labels[phrase]))
                covered.update(range(i, j))
            elif phrase in values:
                hits.append((i, j, values[phrase]))
                covered.update(range(i, j))
            else:
                continue
            break

    # 带字段名的“任意”和“保持”独立于缺省字段。无标签 yes/no 不代表属性或许可。
    bound, consumed = set(), set()
    for i, j, keys in fields:
        if len(keys) != 1:
            continue
        k, = keys
        special = _adjacent(words, i, j, (
            "no preference for the", "no preference on the", "no preference for", "no preference on",
            "don't care about the", "don't care about", "any"),
            (": any", "any", "can be anything", "doesn't matter", "does not matter", "is flexible"))
        if special:
            record("free", *special, k)
        else:
            special = _adjacent(words, i, j, (
                "keep the same", "keep the original", "keep the", "keep my", "keep",
                "leave the", "retain the", "same", "original", "keeping the"),
                ("should stay the same", "should remain the same", "remains the same", "stays the same",
                 "the same", "unchanged", ": same", "same"))
            if special:
                record("keep", *special, k, str(base[k]))
        if not special and k in flags:
            negative = ("without the", "without", "no")
            if words[i:j] in (["waterproof"], ["water", "resistant"]):
                negative += ("not", "non")
            no = _adjacent(words, i, j, negative, ())
            yes = flags[k][1] and _adjacent(
                words, i, j, ("with the", "with", "to have", "has", "includes", "to be"), ())
            if no or yes:
                # “with armrests: no”中的 with 只引出字段，显式值优先。
                explicit = any(a >= j and all(t in _BRIDGE for t in words[j:a])
                               and any(key == k for key, _ in pairs) for a, _, pairs in hits)
                if no or not explicit:
                    special = no or yes
                    record("fixed", *special, k, flags[k][int(no is None)])
        if special:
            bound.add(i)
            consumed.update(range(*special))

    # 定向修订仅在 from A to B 同字段且两端可唯一识别时消去旧值。
    for (i, j, old), (a, b, new) in zip(hits, hits[1:]):
        if i in consumed or a in consumed or not i or words[i-1] != "from" or words[j:a] != ["to"]:
            continue
        label = [(x, keys) for x, y, keys in fields if y == i-1]
        options = {(k, v, w) for k, v in old for key, w in new
                   if key == k and v != w and (k in label[0][1] if label else k not in flags)}
        if len(options) == 1:
            k, v, w = next(iter(options))
            if label:
                bound.add(label[0][0])
            record("replaced", label[0][0] if label else i-1, j, k, v)
            record("fixed", j, b, k, w)
            consumed.update(range(i-1, b))

    # 一个裸值可能属于多个字段。只允许无跨句的邻接标签缩小它的解释集。
    previous = None
    for i, j, pairs in hits:
        if i in consumed:
            continue
        near = [(a, b, keys) for a, b, keys in fields
                if (b <= i and all(t in _BRIDGE for t in words[b:i]))
                or (j <= a and all(t in _BRIDGE for t in words[j:a]))]
        matching = [(a, b, keys) for a, b, keys in near if any(k in keys for k, _ in pairs)]
        choices = {(k, v) for k, v in pairs if any(k in keys for _, _, keys in matching)} if matching else pairs
        start = min([i] + [a for a, _, _ in matching])
        end = max([j] + [b for _, b, _ in matching])
        revision = previous and words[previous[0]:start] in (["instead", "of"], ["rather", "than"])
        if revision:
            choices = {(k, v) for k, v in choices if k == previous[1]}
        if len(choices) != 1:
            conflicts.update(k for k, _ in choices or pairs)
            record("ambiguous", i, j)
            previous = None
            continue
        k, value = next(iter(choices))
        if not matching and (value.casefold() in {"yes", "no", "true", "false", "none"} or
                             (j == i+1 and words[i] in {"a", "i", "in", "one"})):
            if words[i] not in _FILL:
                record("unknown", i, j)
            previous = None
            continue
        bound.update(a for a, _, _ in matching)
        # “新值 instead of 旧值”须两端同字段且旧值确在目录内。
        if revision and previous[2] != value:
            record("replaced", previous[0], end, k, value)
            previous = None
            continue
        if words[end:end+1] == ["instead"] and (end+1 == len(words) or words[end+1] in ".,!;"):
            end += 1
        record("fixed", start, end, k, value)
        previous = (end, k, value)

    for i, j, keys in fields:
        if i not in bound:
            conflicts.update(keys)
            record("unbound", i, j)
    for i, word in enumerate(words):
        if i not in covered and word not in _FILL:
            record("unknown", i, i+1)
    for k in base:
        proposals = claims[k]
        if k in conflicts or len({v for _, v in proposals}) > 1:
            out["conflicts"].append(k)
        elif proposals:
            kind, value = max(proposals)
            if kind == "fixed":
                out["fixed"][k] = value
            else:
                out[kind].append(k)
    out["evidence"].sort(key=lambda x: (x["start"], x["end"]))
    return out
