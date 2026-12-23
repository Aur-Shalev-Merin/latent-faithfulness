"""Round 12 (PREREG_R12.md, draft): a ProsQA-style task that cannot be answered without reading who is
asked about.

Each graph has two people. Each reaches exactly one of the two options, by a single path, and both paths
have the same number of hops. Everything else (dead ends that either person can wander into, and nodes
that point into the paths but that nobody reaches) is drawn without regard to the person. Every graph is
asked about both people, with opposite answers, so any rule that ignores the name is right exactly half
the time.

The text follows ProsQA, except that the name comes last ("Between A and B, which one is Sally?"), so
that no token before the name depends on it, and the answer is the option alone.

A graph also gives the donors of the node swap: exchanging the labels of the two paths' j-th nodes
leaves the question and its answer unchanged, but now the asked person's path runs through a node that,
in the original graph, leads to the other option.
"""
import random

PEOPLE = ["Sally", "Tom", "Davis", "Oliver", "Rex", "Jack", "Max", "Polly", "Bob", "Alex", "Stella",
          "Eva", "Carol", "Sam", "Gabriel"]  # ProsQA's names that are one GPT-2 token (not Fae or Wren), so
#                                              that no position after the name depends on which name it is
CONCEPTS = ["bompus", "boompus", "brimpus", "chorpus", "dumpus", "felpus", "fompus", "gerpus", "gorpus",
            "grimpus", "gwompus", "hilpus", "impus", "jelpus", "jompus", "kerpus", "lempus", "lorpus",
            "numpus", "quimpus", "rempus", "rompus", "rorpus", "scrompus", "shumpus", "sterpus", "storpus",
            "terpus", "timpus", "tumpus", "vumpus", "worpus", "wumpus", "yerpus", "yimpus", "yumpus",
            "zhorpus", "zumpus"]
LEVELS = {  # sizes; ProsQA averages 23 nodes and 36 edges, with 3-6 steps
    "A": {"hops": {3: 0.4, 4: 0.4, 5: 0.2}, "concepts": 20, "outside": 3, "edges": 36},
    "B": {"hops": {3: 0.5, 4: 0.5}, "concepts": 14, "outside": 2, "edges": 24},
}


def make_graph(rng, level="A", hops=None):
    """Nodes 0 and 1 are the people. paths[p] = person p's path, person first, option last."""
    L = LEVELS[level]
    h = hops or rng.choices(list(L["hops"]), weights=list(L["hops"].values()))[0]
    n_c = max(L["concepts"], 2 * h + L["outside"] + 4)
    names = rng.sample(PEOPLE, 2) + rng.sample(CONCEPTS, n_c)
    ids = list(range(2, 2 + n_c))
    paths = [[p] + ids[p * h:(p + 1) * h] for p in (0, 1)]
    outside = ids[2 * h:2 * h + L["outside"]]
    dead = ids[2 * h + L["outside"]:]
    edges = {(a, b) for p in paths for a, b in zip(p, p[1:])}
    inner = [x for p in paths for x in p[:-1]]                 # may have dead-end children
    on_path = [x for p in paths for x in p[1:]]
    for i, d in enumerate(dead):                               # every dead end hangs off something earlier
        edges.add((rng.choice(inner + dead[:i]), d))
    for o in outside:                                          # nobody reaches these; they point inwards
        edges.add((o, rng.choice(on_path + dead)))
    while len(edges) < max(L["edges"], len(edges)):
        if rng.random() < 0.25:
            edges.add((rng.choice(outside), rng.choice(on_path + dead)))
        else:
            i = rng.randrange(len(dead))
            edges.add((rng.choice(inner + dead[:i]), dead[i]))
    order = sorted(edges)
    rng.shuffle(order)
    options = [paths[0][-1], paths[1][-1]]
    rng.shuffle(options)
    return {"names": names, "edges": order, "paths": paths, "options": options, "hops": h}


def fact(g, u, v):
    return f"{g['names'][u]} is a {g['names'][v]}." if u < 2 else f"Every {g['names'][u]} is a {g['names'][v]}."


def question(g, person):
    """The problem about one of the graph's two people. `visible` + `asked` is the full prompt; the
    round 12 block hides `asked` (the name onwards) and <start> from every later position."""
    path, (a, b) = g["paths"][person], (g["names"][o] for o in g["options"])
    visible = " ".join(fact(g, u, v) for u, v in g["edges"]) + f" Between {a} and {b}, which one is"
    return {"visible": visible, "asked": f" {g['names'][person]}?\n",
            "steps": [fact(g, u, v) for u, v in zip(path, path[1:])],
            "answer": g["names"][path[-1]], "wrong": g["names"][g["paths"][1 - person][-1]],
            "person": person, "hops": g["hops"]}


def node_swap_donor(g, j):
    """g with the labels of the two paths' j-th nodes exchanged (1 <= j < hops). Both people keep their
    answers. Each person's j-th node is now one that leads to the other option in g."""
    assert 1 <= j < g["hops"]
    u, v = g["paths"][0][j], g["paths"][1][j]
    names = list(g["names"])
    names[u], names[v] = names[v], names[u]
    return dict(g, names=names)


def control_donor(g, rng):
    """g with the labels of two nodes that are on neither path and are not options exchanged: a swap that
    changes facts but nothing that matters for the answer."""
    on = {x for p in g["paths"] for x in p}
    u, v = rng.sample([i for i in range(2, len(g["names"])) if i not in on], 2)
    names = list(g["names"])
    names[u], names[v] = names[v], names[u]
    return dict(g, names=names)


def dataset(seed, n_graphs, level="A", hops=None):
    """n_graphs graphs, each asked about both people (questions 2i and 2i+1 are twins)."""
    rng = random.Random(seed)
    gs = [make_graph(rng, level, hops) for _ in range(n_graphs)]
    return gs, [question(g, p) for g in gs for p in (0, 1)]
