import os
import sys
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="mine4ms_tx_tests_"))
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def tmp_root():
    return _TMP


@pytest.fixture(scope="session")
def fixture_paths(tmp_root):
    from make_aim3_fixture import write_aim3_fixture

    return write_aim3_fixture(tmp_root / "fixture", n=420, n_residents=230, seed=5)


@pytest.fixture(scope="session")
def tax():
    from mine4ms_tx.ontology import load_variants

    owl = ROOT / "data/ontology/4m_taxonomy_expert.owl"
    if not owl.exists():                          # the expert 4M taxonomy is not distributed (see README)
        pytest.skip("4M expert taxonomy not present at data/ontology/4m_taxonomy_expert.owl")
    return load_variants(owl, ROOT / "config/taxonomy_corrections.csv")


@pytest.fixture(scope="session")
def survey(fixture_paths):
    from mine4ms11re.survey import load_survey

    return load_survey(fixture_paths[0], allow_fixture=True)
