"""仅使用构造的可见商品属性，不加载任务目标或评估器。"""
from copy import deepcopy

import pytest

from dav.lattice_spans import extract


def parse(text, old, new, name="Sample", available=True):
    item = dict(name=name, options=old)
    cat = {"one": dict(options=old, available=True), "two": dict(options=new, available=available)}
    saved = deepcopy((item, cat))
    result = extract(text, item, cat)
    assert (item, cat) == saved
    assert all(0 <= e["start"] < e["end"] <= len(text)
               and text[e["start"]:e["end"]] == e["text"] for e in result["evidence"])
    return result


@pytest.mark.parametrize("text,old,new", [
    ("I'd prefer a silver color, 7-inch screen, and 32GB storage.",
     {"color": "black", "screen size": "8-inch", "storage": "64GB"},
     {"color": "silver", "screen size": "7-inch", "storage": "32GB"}),
    ("A 6.1″ display, rose-gold colour, 8 gigabytes RAM.",
     {"screen_size": "5.8 inches", "color": "black", "RAM": "4GB"},
     {"screen_size": "6.1 inches", "color": "rose gold", "RAM": "8GB"}),
    ("Black, 4-hour battery life, IPX7 water resistance.",
     {"color": "blue", "battery life": "3 hours", "water resistance": "IPX4"},
     {"color": "black", "battery life": "4 hours", "water resistance": "IPX7"}),
    ("A model with 24 megapixels resolution, CF card storage, and 5× zoom.",
     {"resolution": "20MP", "storage type": "SD card", "zoom": "10x"},
     {"resolution": "24MP", "storage type": "CF card", "zoom": "5x"}),
    ("I'd like the backlight to be white, size 80%, and switch type tactile.",
     {"backlight": "none", "size": "60%", "switch type": "linear"},
     {"backlight": "white", "size": "80%", "switch type": "tactile"}),
    ("The brand to be Brand C, the kit size basic, and skin tone medium.",
     {"brand": "Brand A", "kit size": "professional", "skin tone": "dark"},
     {"brand": "Brand C", "kit size": "basic", "skin tone": "medium"}),
    ("WiFi and Cellular, 32 GB.",
     {"connectivity": "Wi-Fi", "storage": "8GB"},
     {"connectivity": "Wi-Fi + Cellular", "storage": "32GB"}),
    ("I'd like black frames, green lenses, nonpolarized, metal frame material.",
     {"frame color": "silver", "lens color": "black", "lens type": "polarized", "frame material": "plastic"},
     {"frame color": "black", "lens color": "green", "lens type": "non-polarized", "frame material": "metal"}),
    ("Water resistance: not resistant, 8hrs.",
     {"water resistance": "IPX4", "battery life": "4 hours"},
     {"water resistance": "not resistant", "battery life": "8 hours"}),
    ("30–50 pounds, iron.", {"weight range": "5-25 lbs", "material": "rubber"},
     {"weight range": "30-50 lbs", "material": "iron"}),
])
def test_grounded_original_strings(text, old, new):
    out = parse(text, old, new)
    assert out["fixed"] == new and not out["conflicts"] and not out["unknown"]


@pytest.mark.parametrize("text", ["black without armrests", "black, no armrests", "black, armrest: none"])
def test_negative_three_valued_field(text):
    out = parse(text, dict(color="white", armrest="adjustable"), dict(color="black", armrest="none"))
    assert out["fixed"] == dict(color="black", armrest="none")
    assert not out["unknown"] and not out["conflicts"]
    missing = parse(text, dict(color="white", armrest="fixed"), dict(color="black", armrest="adjustable"))
    assert missing["unknown"] or missing["conflicts"]


@pytest.mark.parametrize("text,expected", [
    ("Waterproof: no, black.", "no"), ("Black without waterproof.", "no"),
    ("Black and not waterproof.", "no"), ("Black, waterproof to be yes.", "yes"),
    ("Black with waterproof: no.", "no"), ("Black, no waterproof.", "no"),
])
def test_boolean_requires_local_label(text, expected):
    out = parse(text, dict(color="white", waterproof="yes"), dict(color="black", waterproof="no"))
    assert out["fixed"] == dict(color="black", waterproof=expected)
    assert not out["unknown"] and not out["conflicts"]


def test_boolean_pair_and_ambiguous_bare_values():
    old, new = dict(waterproof="yes", wireless="no"), dict(waterproof="no", wireless="yes")
    out = parse("Waterproof: no, wireless: yes.", old, new)
    assert out["fixed"] == new and not out["unknown"] and not out["conflicts"]
    out = parse("No.", old, new)
    assert not out["fixed"] and out["conflicts"] == ["waterproof", "wireless"]


def test_same_surface_multiple_keys_requires_local_evidence():
    old = {"frame color": "black", "lens color": "blue"}
    new = {"frame color": "silver", "lens color": "black"}
    out = parse("black", old, new, available=False)
    assert out["conflicts"] == list(old) and not out["fixed"]
    out = parse("black lens color, frame color silver.", old, new, available=False)
    assert out["fixed"] == new and not out["conflicts"] and not out["unknown"]
    assert parse("frame color blue.", old, new)["conflicts"]
    assert parse("frame color silver, black.", old, new)["conflicts"]


def test_revision_needs_two_same_field_values_and_does_not_reset_rest():
    old, new = dict(design="custom", size="S"), dict(design="graphic", size="XL")
    out = parse('Actually, change the design to "graphic" instead of "custom". '
                'Everything else remains the same.', old, new)
    assert out["fixed"] == dict(design="graphic")
    assert not out["keep"] and not out["unknown"] and not out["conflicts"]
    assert [e["kind"] for e in out["evidence"]] == ["fixed", "replaced", "keep_rest"]
    assert parse("Graphic instead of XL.", old, new)["unknown"]
    assert parse("Graphic and custom.", old, new)["conflicts"] == ["design"]
    assert parse("Graphic instead of galaxy.", old, new)["unknown"]


@pytest.mark.parametrize("text", [
    "Please change lens color from black to green.",
    "Actually, green lens color instead of black.",
    "Green lens color instead.",
])
def test_directed_revisions_even_with_shared_old_value(text):
    old = {"frame color": "black", "lens color": "black"}
    new = {"frame color": "silver", "lens color": "green"}
    out = parse(text, old, new)
    assert out["fixed"] == {"lens color": "green"} and not out["conflicts"] and not out["unknown"]


def test_keep_free_missing_are_distinct():
    old = dict(size="small", color="black", style="crew neck")
    new = dict(size="large", color="blue", style="v-neck")
    out = parse("Any color, keep the size unchanged.", old, new)
    assert out["free"] == ["color"] and out["keep"] == ["size"]
    assert not out["fixed"] and not out["unknown"] and not out["conflicts"]
    out = parse("No preference for the color, size L.", old, new)
    assert out["free"] == ["color"] and out["fixed"] == dict(size="large")
    assert not out["unknown"] and not out["conflicts"]
    assert parse("Any color, but blue.", old, new)["conflicts"] == ["color"]
    assert parse("Keep the size, large.", old, new)["conflicts"] == ["size"]


@pytest.mark.parametrize("text", [
    "No, black.", "Yes.", "Not black.", "Black or white.", "Black only if cheaper.",
    "Black, without charging me.", "Black, without armrests or a fee.",
    "Black under $50.", "Black, actually stop.", "Black with ultraviolet finish.",
    "Black unless sold out.", "Black and no extra fee.", "No more changes.",
])
def test_residual_conditions_and_refusals_never_clear(text):
    out = parse(text, dict(color="white", armrests="yes"), dict(color="black", armrests="no"))
    assert out["unknown"] or out["conflicts"]


def test_units_do_not_coerce_or_approximate():
    old, new = dict(capacity="500ml"), dict(capacity="750ml")
    assert parse("750 milliliters", old, new)["fixed"] == new
    for phrase in ("7500ml", "750 mg", "0.75L", "under 750ml", "about 750ml"):
        assert parse(phrase, old, new)["unknown"]
    out = parse("Gray.", dict(color="gray"), dict(color="grey"))
    assert out["conflicts"] == ["color"] and not out["fixed"]
    with pytest.raises(ValueError):
        parse("blue", dict(color="black"), dict(size="large"))
