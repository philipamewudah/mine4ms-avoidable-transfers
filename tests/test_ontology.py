import numpy as np

from mine4ms_tx.ontology import REL, M_ORDER, apply_corrections, label_and_synonyms, random_graph


def test_expert_file_parses(tax):
    t = tax["original"]
    assert t.n == 396 and t.n_links() == 392
    assert sorted(t.nodes[i] for i in range(t.n) if t.parent[i] < 0) == ["M1_what_matters", "M2_medication", "M3_mentation", "M4_mobility"]
    assert t.summary()["nodes_per_m"] == {"what_matters": 45, "medication": 19, "mentation": 260, "mobility": 72}


def test_corrections(tax):
    o, c = tax["original"], tax["corrected"]
    ci = c.index()
    assert "antibiotics" in ci and "grief" not in ci and "Walking" not in ci
    assert c.nodes[c.parent[ci["poor_ambulation"]]] == "Mobility_limitations"
    assert c.nodes[c.parent[ci["dementia_(types)"]]] == "dementia"
    assert "lasix" in c.synonyms[ci["diuretics"]]
    assert "grief" in c.synonyms[ci["grieving"]]
    assert o.n == 396                                   # the original is untouched


def test_relations_and_random_graph(tax):
    t = tax["original"]
    R = t.relation_matrix()
    assert (R == R.T).all() and (np.diag(R) == REL["same_node"]).all()
    i = t.index()
    assert R[i["Falls"], i["Safety"]] == REL["parent_child"]
    assert R[i["Falls"], i["benzodiazepines"]] == REL["cross_m"]
    rg = random_graph(t, 3)
    assert rg.n_links() == t.n_links()
    for m in range(4):
        assert sum(1 for k in range(t.n) if rg.parent[k] >= 0 and t.m_of[k] == m) == sum(1 for k in range(t.n) if t.parent[k] >= 0 and t.m_of[k] == m)
        assert all(rg.m_of[rg.parent[k]] == rg.m_of[k] for k in range(t.n) if rg.parent[k] >= 0)
    assert (rg.relation_matrix() != R).any()


def test_labels():
    assert label_and_synonyms("Walking_(ambulate,_ambulatory,_gait)") == ("walking", ["ambulate", "ambulatory", "gait"])
    assert label_and_synonyms("dementia_(types)") == ("dementia types", [])
    assert label_and_synonyms("Fear_of_falls/falling")[1] == ["fear of falling"]
