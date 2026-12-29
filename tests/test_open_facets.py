"""合成属性目录，无账户与交易入口。"""
from copy import deepcopy
from itertools import product
import pytest
from dav.open_facets import solve


def fixture():
    rows = {c+"_"+s:dict(options=dict(color=c,size=s),available=c!="yellow")
            for c,s in product(("black","blue","yellow"),("small","medium","large"))}
    item = dict(name="Garment",item_id="blue_medium",options=deepcopy(rows["blue_medium"]["options"]))
    return item,rows


@pytest.mark.parametrize("text",[
    "Exchange my blue Garment for black and the size to large.",
    "From blue to black, from medium to large.",
    "Change the color to black, not blue, and size to large.",
    "Black instead of blue, size L.",
    "Size: large, colour: black.",
])
def test_all_fields_and_direction(text):
    item,rows = fixture()
    prev = deepcopy((item,rows))
    assert solve(item,rows,[text])==dict(ids=["black_large"],missing=[],blocked=False)
    assert prev==(item,rows)


def test_reopen_and_preserve():
    item,rows = fixture()
    turns = ["Black, keep the size the same."]
    assert solve(item,rows,turns)["ids"]==["black_medium"]
    turns += ["Actually size large."]
    assert solve(item,rows,turns)["ids"]==["black_large"]
    turns += ["Size small instead, use credit_card_1111."]
    assert solve(item,rows,turns)["ids"]==["black_small"]
    assert solve(item,rows,turns+["Actually keep the original color."])["ids"]==["blue_small"]
    assert solve(item,rows,["Black, any size."])["ids"]==["black_large","black_medium","black_small"]


@pytest.mark.parametrize("text",["Black only if available.","Black for under $30.","Don't change the color.",
                                  "Black unless it costs more.","Cheapest black.","###STOP###"])
def test_blocked(text):
    r = solve(*fixture(),[text])
    assert r["blocked"] and not r["ids"]


@pytest.mark.parametrize("text",["Black or blue.","Yellow.","Black and blue.","Blue, medium.",
                                  "Size large, lavender.","Color: magenta, size: large.",
                                  "Not blue.","Black, not black.","Black, size unknown."])
def test_never_infer_from_ambiguous_or_old(text):
    r = solve(*fixture(),[text])
    assert not r["ids"] and r["missing"]


def test_correct_conflict_or_sold_out():
    assert solve(*fixture(),["Blue or black.","Black."])["ids"]==["black_medium"]
    assert solve(*fixture(),["Yellow.","Black."])["ids"]==["black_medium"]


def test_units_structured_values_and_same_number():
    item = dict(name="Device",item_id="1",options={"screen_size":"12 inches","storage":"16 GB"})
    rows = {"1":dict(options=dict(item["options"]),available=True),
            "2":dict(options={"screen_size":"14 inches","storage":"32 GB"},available=True),
            "3":dict(options={"screen_size":"16 inches","storage":"32 GB"},available=True)}
    for text in ('14" and 32GB.', "Screen size: 14, storage: 32.", "14-inch with 32 gigabytes."):
        assert solve(item,rows,[text])["ids"]==["2"]
    assert not solve(item,rows,["16 and 32 GB."])["ids"]


def test_ambiguous_axes_and_duplicate_variants():
    item = dict(name="Unit",item_id="1",options=dict(inner="black",outer="black"))
    rows = {"2":dict(options=dict(inner="black",outer="white"),available=True),
            "3":dict(options=dict(inner="white",outer="black"),available=True)}
    assert not solve(item,rows,["White."])["ids"]
    assert solve(item,rows,["Outer to white."])["ids"]==["2"]
    rows["4"] = deepcopy(rows["2"])
    assert solve(item,rows,["Outer to white."])["blocked"]


def test_yes_is_not_a_binary_spec_and_relative_size_needs_a_value():
    item = dict(name="Unit",item_id="1",options=dict(size="10",waterproof="no"))
    rows = {"2":dict(options=dict(size="11",waterproof="no"),available=True),
            "3":dict(options=dict(size="11",waterproof="yes"),available=True)}
    assert solve(item,rows,["Yes, size 11."])["ids"]==["2"]
    assert solve(item,rows,["Size 11, waterproof=yes."])["ids"]==["3"]
    assert solve(item,rows,["A bigger pair, size 11."])["ids"]==["2"]
    assert not solve(item,rows,["A smaller pair, size 11."])["ids"]
    assert not solve(item,rows,["A bigger pair, waterproof=yes."])["ids"]


def test_compare_explicit_same_unit_capacity():
    item = dict(name="Unit",item_id="1",options=dict(capacity="500 ml",color="black"))
    rows = {"2":dict(options=dict(capacity="750 ml",color="black"),available=True),
            "3":dict(options=dict(capacity="500 ml",color="blue"),available=True)}
    assert solve(item,rows,["A larger capacity, 750 milliliters."])["ids"]==["2"]
    assert not solve(item,rows,["A smaller capacity, 750 ml."])["ids"]
    assert not solve(item,rows,["Blue, larger capacity."])["ids"]
