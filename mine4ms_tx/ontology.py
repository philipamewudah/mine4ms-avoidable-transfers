"""
Expert 4M taxonomy (OWL, rdfs:subClassOf only) -> an in-memory tree used for
  * concept identities (one concept token per taxonomy node),
  * taxonomy-initialised concept embeddings (node label text -> encoder),
  * the soft ontology attention bias b(relation) (pairwise relation TYPE between two nodes),
  * the random-graph control (same nodes, same number of parent links per M, random parents).

Two variants are built from the same file:
  original   the expert file as delivered (the control arm)
  corrected  the expert file + the edits listed in config/taxonomy_corrections.csv (each edit carries a written rationale;
             all edits are PROPOSALS for the expert team to confirm or reject - they are not the Aim 2 ontology)

The Aim 2 formal ontology (cross-domain relations such as affects / contributesToRiskOf) does not exist yet, so only taxonomy relations are
used. Relation types (index -> meaning) are fixed in REL_TYPES so that learned bias weights are comparable between runs.
"""
from __future__ import annotations

import csv
import html
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
RDFS = "{http://www.w3.org/2000/01/rdf-schema#}"
OWL_CLASS = "http://www.w3.org/2002/07/owl#Class"

M_ROOTS = {"M1_what_matters": "what_matters", "M2_medication": "medication", "M3_mentation": "mentation", "M4_mobility": "mobility"}
M_ORDER = ["what_matters", "medication", "mentation", "mobility"]          # index = M id used everywhere in the package

# relation TYPE between two tokens (index is stable; 0 = no relation, its bias is learned too)
REL_TYPES = ["none", "same_node", "parent_child", "ancestor_descendant", "siblings", "same_branch", "same_m", "cross_m"]
REL = {r: i for i, r in enumerate(REL_TYPES)}


def _frag(iri: str) -> str:
    return iri.split("#", 1)[1] if "#" in iri else iri.rsplit("/", 1)[-1]


def label_and_synonyms(node_id: str) -> Tuple[str, List[str]]:
    """'Walking_(ambulate,_ambulatory,_gait)' -> ('walking', ['ambulate', 'ambulatory', 'gait']);
    'Fear_of_falls/falling' -> ('fear of falls', ['fear of falling'])."""
    s = html.unescape(node_id).replace("_", " ").replace("’", "'").strip()
    syn: List[str] = []
    s = re.sub(r"\((types|stages)\)", r"\1", s)              # 'dementia (types)' is a category name, not a synonym
    for inner in re.findall(r"\(([^)]*)\)", s):
        syn += [x.strip() for x in inner.split(",") if x.strip()]
    base = re.sub(r"\([^)]*\)", " ", s)
    base = re.sub(r"\s+", " ", base).strip()
    if "/" in base:
        parts = [p.strip() for p in base.split("/") if p.strip()]
        head = parts[0]
        for p in parts[1:]:
            # 'Fear of falls/falling' -> 'fear of falling' ; 'Accident/accidental fall' -> 'accidental fall'
            words = head.split(" ")
            syn.append((" ".join(words[:-1]) + " " + p).strip() if len(p.split(" ")) == 1 and len(words) > 1 else p)
        base = head
    if base.lower().startswith(("m1 ", "m2 ", "m3 ", "m4 ")):
        base = base[3:]
    return base.lower(), [x.lower() for x in syn]


@dataclass
class Taxonomy:
    name: str
    nodes: List[str]                                   # node ids (index = node index)
    parent: List[int]                                  # parent index, -1 for an M root
    labels: List[str]
    synonyms: List[List[str]]
    m_of: List[int]                                    # M index of every node
    provenance: List[str] = field(default_factory=list)   # 'expert' | 'added: <rationale>' | 'moved: ...'
    edits: List[Dict[str, str]] = field(default_factory=list)

    # -------------------------------------------------------------------------------------------------
    @property
    def n(self) -> int:
        return len(self.nodes)

    def index(self) -> Dict[str, int]:
        return {k: i for i, k in enumerate(self.nodes)}

    def root_of_m(self, m: int) -> int:
        return self.nodes.index([k for k, v in M_ROOTS.items() if M_ORDER.index(v) == m][0])

    def depth(self, i: int) -> int:
        d = 0
        while self.parent[i] >= 0:
            i, d = self.parent[i], d + 1
        return d

    def ancestors(self, i: int) -> List[int]:
        out = []
        while self.parent[i] >= 0:
            i = self.parent[i]
            out.append(i)
        return out

    def branch(self, i: int) -> int:
        """Top-level child of the M root on the path to i (the root itself for a root)."""
        path = [i] + self.ancestors(i)
        return path[-2] if len(path) >= 2 else path[-1]

    def path_labels(self, i: int) -> List[str]:
        return [self.labels[j] for j in reversed([i] + self.ancestors(i))]

    def node_text(self, i: int) -> str:
        """Text used to embed a node (taxonomy-initialised concept embedding and the span->concept mapper)."""
        syn = f" ({', '.join(self.synonyms[i])})" if self.synonyms[i] else ""
        return f"{self.labels[i]}{syn}. 4M domain: {M_ORDER[self.m_of[i]].replace('_', ' ')}. Path: {' > '.join(self.path_labels(i))}"

    def surface_forms(self, i: int) -> List[str]:
        return [self.labels[i]] + list(self.synonyms[i])

    # -------------------------------------------------------------------------------------------------
    def relation_matrix(self) -> np.ndarray:
        """n x n int8 matrix of REL types between nodes (same_node on the diagonal)."""
        n = self.n
        anc = [set(self.ancestors(i)) for i in range(n)]
        br = np.array([self.branch(i) for i in range(n)])
        m = np.array(self.m_of)
        par = np.array(self.parent)
        R = np.full((n, n), REL["cross_m"], dtype=np.int8)
        same_m = m[:, None] == m[None, :]
        R[same_m] = REL["same_m"]
        R[same_m & (br[:, None] == br[None, :])] = REL["same_branch"]
        sib = (par[:, None] == par[None, :]) & (par[:, None] >= 0)
        R[sib] = REL["siblings"]
        for i in range(n):
            for a in anc[i]:
                R[i, a] = R[a, i] = REL["ancestor_descendant"]
            if par[i] >= 0:
                R[i, par[i]] = R[par[i], i] = REL["parent_child"]
        np.fill_diagonal(R, REL["same_node"])
        return R

    def n_links(self) -> int:
        return int(sum(1 for p in self.parent if p >= 0))

    def summary(self) -> Dict[str, object]:
        per_m = {M_ORDER[k]: int(sum(1 for v in self.m_of if v == k)) for k in range(4)}
        return {"name": self.name, "n_nodes": self.n, "n_links": self.n_links(), "max_depth": max(self.depth(i) for i in range(self.n)),
                "nodes_per_m": per_m, "n_edits": len(self.edits)}


# ------------------------------------------------------------------------------------------------------
def load_owl(path: Path, name: str = "original") -> Taxonomy:
    tree = ET.parse(str(path))
    parent_of: Dict[str, Optional[str]] = {}
    for d in tree.getroot().iter(RDF + "Description"):
        about = d.get(RDF + "about") or ""
        types = [t.get(RDF + "resource") for t in d.findall(RDF + "type")]
        if OWL_CLASS not in types:
            continue
        nid = _frag(about)
        sub = d.find(RDFS + "subClassOf")
        parent_of[nid] = _frag(sub.get(RDF + "resource")) if sub is not None else None
    missing = {p for p in parent_of.values() if p and p not in parent_of}
    if missing:
        raise ValueError(f"OWL file has parents that are not declared classes: {sorted(missing)[:5]}")
    roots = [k for k, v in parent_of.items() if v is None]
    if sorted(roots) != sorted(M_ROOTS):
        raise ValueError(f"expected exactly the four M roots {sorted(M_ROOTS)}, found {roots}")
    # stable order: roots in M order, then breadth-first, children alphabetical
    order: List[str] = []
    kids: Dict[str, List[str]] = {}
    for k, v in parent_of.items():
        if v:
            kids.setdefault(v, []).append(k)
    for r in sorted(M_ROOTS, key=lambda x: M_ORDER.index(M_ROOTS[x])):
        q = [r]
        while q:
            x = q.pop(0)
            order.append(x)
            q += sorted(kids.get(x, []), key=str.lower)
    if len(order) != len(parent_of):
        raise ValueError("taxonomy contains a cycle or a node not reachable from an M root")
    idx = {k: i for i, k in enumerate(order)}
    par = [idx[parent_of[k]] if parent_of[k] else -1 for k in order]
    labs, syns = zip(*[label_and_synonyms(k) for k in order])
    m_of = []
    for i, k in enumerate(order):
        j = i
        while par[j] >= 0:
            j = par[j]
        m_of.append(M_ORDER.index(M_ROOTS[order[j]]))
    return Taxonomy(name, list(order), par, list(labs), [list(s) for s in syns], m_of, ["expert"] * len(order))


# ------------------------------------------------------------------------------------------------------
CORRECTION_COLUMNS = ["op", "node", "target", "label", "synonyms", "rationale"]


def read_corrections(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if (r.get("op") or "").strip() and not (r.get("op") or "").startswith("#")]
    for r in rows:
        if r["op"] not in ("add", "move", "merge", "synonym"):
            raise ValueError(f"unknown correction op {r['op']!r}")
        if not (r.get("rationale") or "").strip():
            raise ValueError(f"correction for {r['node']} has no rationale")
    return rows


def apply_corrections(base: Taxonomy, edits: Sequence[Dict[str, str]], name: str = "corrected") -> Taxonomy:
    """Returns a NEW taxonomy. Ops:
         add      node (new id) under target, with label/synonyms
         move     node to a new parent (target)
         merge    node into target: node is removed, its children move to target, its label + synonyms become target synonyms
         synonym  add synonyms to node (used for drug names and common nursing wording)"""
    nodes, labels = list(base.nodes), list(base.labels)
    parent = {base.nodes[i]: (base.nodes[p] if p >= 0 else None) for i, p in enumerate(base.parent)}
    syn = {k: list(s) for k, s in zip(base.nodes, base.synonyms)}
    lab = dict(zip(base.nodes, labels))
    prov = dict(zip(base.nodes, base.provenance))
    for e in edits:
        op, node, target = e["op"], e["node"].strip(), (e.get("target") or "").strip()
        sy = [s.strip().lower() for s in (e.get("synonyms") or "").split(";") if s.strip()]
        if op == "add":
            if node in parent:
                raise ValueError(f"add: {node} exists")
            if target not in parent:
                raise ValueError(f"add: parent {target} not found")
            parent[node], syn[node] = target, sy
            lab[node] = (e.get("label") or label_and_synonyms(node)[0]).strip().lower()
            prov[node] = "added: " + e["rationale"]
        elif op == "move":
            if node not in parent or target not in parent:
                raise ValueError(f"move: {node} or {target} not found")
            parent[node] = target
            prov[node] = f"moved from {base.nodes[base.parent[base.nodes.index(node)]] if node in base.nodes else '?'}: " + e["rationale"]
        elif op == "merge":
            if node not in parent or target not in parent:
                raise ValueError(f"merge: {node} or {target} not found")
            for k, v in list(parent.items()):
                if v == node:
                    parent[k] = target
            syn[target] = list(dict.fromkeys(syn[target] + [lab[node]] + syn[node]))
            prov[target] = prov[target] + f" | absorbed {node}: " + e["rationale"]
            for d in (parent, syn, lab, prov):
                d.pop(node, None)
        elif op == "synonym":
            if node not in parent:
                raise ValueError(f"synonym: {node} not found")
            syn[node] = list(dict.fromkeys(syn[node] + sy))
    # rebuild in the same canonical order as load_owl
    kids: Dict[str, List[str]] = {}
    for k, v in parent.items():
        if v:
            kids.setdefault(v, []).append(k)
    order: List[str] = []
    for r in sorted(M_ROOTS, key=lambda x: M_ORDER.index(M_ROOTS[x])):
        q = [r]
        while q:
            x = q.pop(0)
            order.append(x)
            q += sorted(kids.get(x, []), key=str.lower)
    if len(order) != len(parent):
        raise ValueError("corrections produced a cycle or an orphan")
    idx = {k: i for i, k in enumerate(order)}
    par = [idx[parent[k]] if parent[k] else -1 for k in order]
    m_of = []
    for i in range(len(order)):
        j = i
        while par[j] >= 0:
            j = par[j]
        m_of.append(M_ORDER.index(M_ROOTS[order[j]]))
    return Taxonomy(name, order, par, [lab[k] for k in order], [syn[k] for k in order], m_of, [prov[k] for k in order], list(edits))


def random_graph(tax: Taxonomy, seed: int) -> Taxonomy:
    """Key control: same nodes, same M of every node, same number of parent links per M; parents drawn at random (a random tree per M).
    Concept identities and embeddings are untouched - only the relation structure that feeds b(relation) changes."""
    rng = np.random.RandomState(seed)
    par = [-1] * tax.n
    for m in range(4):
        members = [i for i in range(tax.n) if tax.m_of[i] == m]
        root = tax.root_of_m(m)
        rest = [i for i in members if i != root]
        rng.shuffle(rest)
        placed = [root]
        for i in rest:
            par[i] = placed[rng.randint(len(placed))]
            placed.append(i)
    assert sum(p >= 0 for p in par) == tax.n_links()
    return Taxonomy(tax.name + "_randomgraph", tax.nodes, par, tax.labels, tax.synonyms, tax.m_of, tax.provenance, tax.edits)


def load_variants(owl: Path, corrections: Optional[Path]) -> Dict[str, Taxonomy]:
    orig = load_owl(owl, "original")
    out = {"original": orig}
    if corrections is not None and Path(corrections).exists():
        out["corrected"] = apply_corrections(orig, read_corrections(Path(corrections)))
    return out


def audit_taxonomy(tax: Taxonomy) -> Dict[str, object]:
    """Facts the report prints about a taxonomy (duplicate surface forms across nodes, depth, per-M counts)."""
    seen: Dict[str, List[str]] = {}
    for i in range(tax.n):
        for s in tax.surface_forms(i):
            seen.setdefault(s, []).append(tax.nodes[i])
    dups = {k: v for k, v in seen.items() if len(v) > 1}
    return {**tax.summary(), "duplicate_surface_forms": dups}
