import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
import pipeline as p


def test_preprocess_replaces_url_and_stopwords():
    assert p.preprocess("Verify the accounts at http://x.com/a") == "verify account urltoken"


def test_url_features():
    f = dict(zip(p.URL_FEATURES, p.extract_url_features("go http://192.0.2.1/login")))
    assert f["n_urls"] == 1 and f["has_ip"] == 1 and f["suspicious_words"] == 1
    assert p.extract_url_features("no links") == [0.0] * len(p.URL_FEATURES)


def test_fuse_uses_text_only_without_url():
    out = p.fuse(np.array([.8, .8]), np.array([.2, .2]), np.array([True, False]), .5)
    assert np.allclose(out, [.5, .8])


def test_demo_runs_end_to_end():
    assert p.run(p.demo_data())["test"]["Hybrid (fusion)"]["f1"] > 0.9
