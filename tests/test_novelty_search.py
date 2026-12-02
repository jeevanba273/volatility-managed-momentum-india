import json

from vmm import novelty


def test_build_queries_cover_core_terms():
    q = [s.lower() for s in novelty.build_queries()]
    for term in ("volatility-managed momentum", "momentum crash india", "risk-managed momentum india",
                 "constant volatility momentum emerging"):
        assert any(term in s for s in q), term


def test_abstract_from_inverted_index():
    inv = {"Momentum": [0], "crashes": [1], "in": [2], "India": [3]}
    assert novelty.abstract_text(inv) == "Momentum crashes in India"


def test_key_never_written(tmp_path):
    secret = "SECRETKEY123456"

    def fake_get(url, params, timeout):
        assert params["api_key"] == secret

        class R:
            status_code = 200

            def raise_for_status(self):
                pass

            def json(self):
                return {"results": [{"id": "W1", "doi": "https://doi.org/10.1/x", "title": "A", "publication_year": 2020,
                                     "primary_location": {"source": {"display_name": "J"}},
                                     "abstract_inverted_index": {"word": [0]}}]}
        return R()

    works = novelty.run_openalex(["q1", "q2"], key=secret, get=fake_get)
    assert len(works) == 1  # de-duplicated by DOI
    out = tmp_path / "w.json"
    novelty.save_works(works, out)
    assert secret not in out.read_text()
    assert json.loads(out.read_text())[0]["venue"] == "J"
