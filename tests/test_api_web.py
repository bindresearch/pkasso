import importlib.util

import pytest


WEB_DEPENDENCIES_AVAILABLE = all(
    importlib.util.find_spec(module) is not None
    for module in ("fastapi", "jinja2", "multipart", "itsdangerous")
)


@pytest.mark.skipif(not WEB_DEPENDENCIES_AVAILABLE, reason="requires pkasso[webserver]")
def test_model_selection_preserves_optional_dependency_error():
    from pkasso.api.web import dependency_message

    exc = ModuleNotFoundError(
        "Uni-pKa support is not installed. Install it with "
        "`python -m pip install 'pkasso[unipka]'`."
    )

    assert dependency_message(exc) == str(exc)


@pytest.mark.skipif(not WEB_DEPENDENCIES_AVAILABLE, reason="requires pkasso[webserver]")
def test_web_routes_expose_scan_submission_and_lazy_microstates():
    from pkasso.api.web import app

    routes = {
        (route.path, frozenset(getattr(route, "methods", ()) or ()))
        for route in app.routes
    }

    assert ("/predict", frozenset({"POST"})) in routes
    assert ("/microstates", frozenset({"POST"})) in routes
    assert ("/scan/plot", frozenset({"GET"})) in routes
    assert not any(path == "/scan" for path, _ in routes)


@pytest.mark.skipif(not WEB_DEPENDENCIES_AVAILABLE, reason="requires pkasso[webserver]")
def test_tautomer_scans_have_independent_plots_and_exports(monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from pkasso import tautomers
    from pkasso.api import chemistry, web

    monkeypatch.setattr(tautomers, "_predict_scores", lambda smiles, device: [
        {"CCC(=O)CN": 0.95, "CC=C(O)CN": 0.35}.get(s, 0.1) for s in smiles
    ])
    monkeypatch.setattr(chemistry, "figure_to_svg", lambda fig: "<svg/>")
    monkeypatch.setattr(web, "sdf_for_state", lambda scan: scan.smiles_out[0].encode())
    client = TestClient(web.app)
    response = client.post("/predict", data={
        "smiles": "CCC(=O)CN", "tautomer_search": "on", "tautomer_model": "attentivefp",
        "tautomer_cutoff": "0.3", "max_retain_tautomers": "2",
    })
    html = response.text
    assert html.index("0.9500") < html.index("0.3500")
    assert html.count("Input molecule") == html.count("Processed input SMILES") == 2
    assert html.index("<code>CCC(=O)CN</code>") < html.index("<code>CC=C(O)CN</code>")
    assert html.count('class="tautomer-panel" open') == 1
    assert 'hx-target="#scan-plot-2"' in html
    assert 'hx-target="#microstate-output-2"' in html
    assert client.get("/scan/plot?highlight_idx=1&tautomer=2").text == "<svg/>"
    assert client.get("/scan/plot?tautomer=3").status_code == 404

    for rank, ph, fragment in [(2, 8, "CC=C"), (1, 7, "CCC(=O)")]:
        result = client.post("/microstates", data={"tautomer": rank, "ph": ph})
        assert fragment in result.text and f"&amp;tautomer={rank}" in result.text
        sdf = client.get("/download/sdf", params={"tautomer": rank, "ph": ph})
        assert fragment in sdf.text and f"_t0{rank}.sdf" in sdf.headers["content-disposition"]

    page = client.get("/").text
    assert 'id="phRange-2" name="ph" type="range" min="0" max="14" step="0.1" value="8.0"' in page
    assert 'id="phRange-1" name="ph" type="range" min="0" max="14" step="0.1" value="7.0"' in page


@pytest.mark.skipif(not WEB_DEPENDENCIES_AVAILABLE, reason="requires pkasso[webserver]")
def test_single_scan_draws_the_processed_input(monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from pkasso.api import render, web

    monkeypatch.setattr(render, "scan_plot_svg", lambda *args: "<svg/>")
    client = TestClient(web.app)
    html = client.post("/predict", data={"smiles": "CC[NH3+].[Cl-]"}).text
    header = html.split("Full pH scan")[0]
    assert "Input molecule" in header and "Processed input SMILES" in header
    assert "<svg" in header and "<code>CCN</code>" in header
