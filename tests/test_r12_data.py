"""Checks of the round 12 task (src/r12_data.py). No model."""
import os
import sys
from collections import deque

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import r12_data as D  # noqa: E402


def reach(edges, src, directed=True):
    adj = {}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
        if not directed:
            adj.setdefault(v, []).append(u)
    dist, todo = {src: 0}, deque([src])
    while todo:
        x = todo.popleft()
        for y in adj.get(x, []):
            if y not in dist:
                dist[y] = dist[x] + 1
                todo.append(y)
    return dist


def n_paths(edges, a, b):
    return 1 if a == b else sum(n_paths(edges, v, b) for u, v in edges if u == a)


@pytest.mark.parametrize("level,hops", [("A", None), ("B", None), ("A", 7)])
def test_graphs(level, hops):
    gs, qs = D.dataset(1, 300, level, hops)
    for g in gs:
        for p in (0, 1):
            d = reach(g["edges"], p)
            assert d[g["paths"][p][-1]] == g["hops"] and g["paths"][1 - p][-1] not in d
            assert n_paths(g["edges"], p, g["paths"][p][-1]) == 1
            assert not set(g["paths"][1 - p]) & set(d)
        assert len(set(g["names"])) == len(g["names"])


def test_twins_differ_only_after_the_visible_part():
    _, qs = D.dataset(2, 200)
    for a, b in zip(qs[0::2], qs[1::2]):
        assert a["visible"] == b["visible"] and a["asked"] != b["asked"]
        assert (a["answer"], a["wrong"]) == (b["wrong"], b["answer"])
        assert len(a["steps"]) == a["hops"] and a["steps"][-1].endswith(f" {a['answer']}.")
        name = a["asked"].strip(" ?\n")
        assert sum(name in s for s in a["steps"]) == 1 and name in a["steps"][0]  # gone once step 1 is replaced


def test_node_swap_donor():
    """The donor asks the same question with the same answer, and its j-th node leads to the other
    option in the base graph."""
    gs, _ = D.dataset(3, 200)
    for g in gs:
        ix = {n: i for i, n in enumerate(g["names"])}
        for j in range(1, g["hops"]):
            d = D.node_swap_donor(g, j)
            for p in (0, 1):
                qa, qd = D.question(g, p), D.question(d, p)
                assert (qa["asked"], qa["answer"]) == (qd["asked"], qd["answer"])
                assert qa["visible"].split(" Between ")[1] == qd["visible"].split(" Between ")[1]
                node = ix[d["names"][g["paths"][p][j]]]      # label of the donor's j-th node, found in the base
                r = reach(g["edges"], node)
                assert g["paths"][1 - p][-1] in r and g["paths"][p][-1] not in r


def test_deterministic():
    assert D.dataset(5, 20)[1] == D.dataset(5, 20)[1] != D.dataset(6, 20)[1]
