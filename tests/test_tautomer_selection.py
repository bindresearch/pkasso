"""Exercise selection and the real protonation workflow without downloading weights."""

import sys

import pytest
from click.testing import CliRunner
from rdkit import Chem

from pkasso import TautomerResult, batch_protonate, protonate, protonate_tautomers, scan_pH, scan_pH_tautomers
from pkasso import tautomers
from pkasso.cli import cli
from pkasso.main import preprocess
from pkasso.postprocess import Scan

KETO = "CC(=O)CC(C)=O"
ENOL = "CC(=O)C=C(C)O"


@pytest.fixture
def scored(monkeypatch):
    batches = []

    def predict(smiles, device):
        batches.append(smiles)
        return [{ENOL: 0.8, KETO: 0.43}.get(s, 0.1) for s in smiles]

    monkeypatch.setattr(tautomers, "_predict_scores", predict)
    return batches


def test_top_score_and_independent_results(scored, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected RDKit ranking")

    monkeypatch.setattr(tautomers, "best_tautomer_smiles", unexpected)
    entries = protonate_tautomers(KETO, pH=7.4, cutoff_export=0)
    assert len(scored) == 1 and len(set(scored[0])) == 5
    assert isinstance(entries, list) and all(isinstance(e, TautomerResult) for e in entries)
    assert [(e.rank, e.score, e.tautomer_smiles) for e in entries] == [(1, 0.8, ENOL), (2, 0.43, KETO)]
    for entry in entries:
        assert entry.tautomer_model == "attentivefp" and not entry.fallback
        smiles, mols = entry.result
        assert isinstance(smiles, tuple) and isinstance(mols, tuple)
        assert all(isinstance(m, Chem.Mol) for m in mols)
        assert sum(float(m.GetProp("Probability")) for m in mols) == pytest.approx(1)
        assert smiles == protonate(entry.tautomer_smiles, pH=7.4, tautomer_model=None, cutoff_export=0)[0]
    assert protonate(KETO, pH=7.4, tautomer_model="attentivefp", cutoff_export=0)[0] == entries[0].result[0]

    scans = scan_pH_tautomers(KETO, pHs=[6, 7.4, 8], cutoff_export=0)
    assert isinstance(scans, list) and len(scans) == 2
    assert scans[0].result.pkas_macro != scans[1].result.pkas_macro
    for scan, entry in zip(scans, entries):
        assert isinstance(scan.result, Scan)
        assert scan.result.molecule_at(7.4).smiles == entry.result[0]
    assert isinstance(scan_pH(KETO, pHs=[6, 8], tautomer_model="attentivefp"), Scan)


def test_cutoff_retention_and_fallback(scored):
    def selected(cutoff, limit):
        return [e.tautomer_smiles for e in protonate_tautomers(KETO, tautomer_cutoff=cutoff, max_retain_tautomers=limit)]

    expected = [ENOL, KETO, *sorted(set(tautomers._attentivefp_candidates(Chem.MolFromSmiles(KETO), 20)) - {ENOL, KETO})]
    assert selected(None, 5) == selected(0.0, 5) == expected
    assert selected(0.0, 1) == [ENOL]
    assert selected(0.5, 5) == [ENOL]
    (entry,) = protonate_tautomers(KETO, tautomer_cutoff=1)
    assert entry.fallback and entry.score == 0.8
    (entry,) = protonate_tautomers("CCO")
    assert entry.rank == 1 and entry.score == 0.1 and entry.fallback


def test_batch_keeps_group_boundaries_and_skips_singletons(scored):
    result = batch_protonate([KETO, "CCO", Chem.MolFromSmiles(ENOL)], tautomer_model="attentivefp", progress=False)
    assert len(scored) == 1 and len(scored[0]) == 10
    assert isinstance(result, tuple) and all(isinstance(items, list) for items in result)
    assert result[0] == [protonate(s, tautomer_model=None)[0] for s in [ENOL, "CCO", ENOL]]


@pytest.mark.parametrize("smiles", ["C[N+](C)(C)C", "O=[N+]([O-])c1ccccc1"])
def test_residual_charge_bypasses_attentivefp(smiles, scored, caplog):
    (entry,) = protonate_tautomers(smiles)
    (scan,) = scan_pH_tautomers(smiles, pHs=[6, 8])
    assert not scored and "Residual formal charges" in caplog.text
    for item in (entry, scan):
        assert (item.rank, item.tautomer_model, item.score, item.fallback) == (1, "rdkit", None, True)
    assert isinstance(scan.result, Scan)
    assert entry.result[0] == protonate(smiles, tautomer_model="attentivefp")[0]
    caplog.clear()
    protonate(smiles, tautomer_model=None)
    assert "Residual formal charges" not in caplog.text


def test_overflow_and_missing_optional_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "tautomerinfer", None)
    (entry,) = protonate_tautomers(KETO, max_enumerate_tautomers=4)
    assert entry.tautomer_smiles == KETO and entry.fallback and entry.score is None
    with pytest.raises(ModuleNotFoundError, match=r"pkasso\[tautomer\]"):
        protonate_tautomers(KETO, max_enumerate_tautomers=5)
    assert protonate("CCO", tautomer_model="attentivefp")[0] == ("CCO",)


@pytest.mark.parametrize("smiles", ["C[C@H](F)C(=O)C", "CC/C=C/C(=O)C"])
def test_stereo_and_maps(smiles, scored):
    expected = Chem.MolToSmiles(Chem.MolFromSmiles(smiles))
    mol, actual = preprocess(smiles)
    assert actual == expected
    assert [atom.GetAtomMapNum() for atom in mol.GetAtoms()] == list(range(1, mol.GetNumAtoms() + 1))
    assert expected in [e.tautomer_smiles for e in protonate_tautomers(smiles, tautomer_cutoff=None)]


def test_reject_incompatible_options():
    for cutoff in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tautomer_cutoff"):
            protonate_tautomers("CCO", tautomer_cutoff=cutoff)
    with pytest.raises(ValueError, match="attentivefp"):
        protonate_tautomers("CCO", tautomer_model="rdkit")
    with pytest.raises(TypeError, match="tautomer_model=None"):
        protonate("CCO", tautomer_search=False)
    with pytest.raises(TypeError, match="tautomer_cutoff"):
        batch_protonate(["CCO"], tautomer_cutoff=0.3)


def test_cli_separates_tautomers(tmp_path, scored):
    args = [
        "single",
        "--smiles",
        KETO,
        "--tautomer-model",
        "attentivefp",
        "--tautomer-mode",
        "stable",
        "--txt-out",
        str(tmp_path / "out.txt"),
    ]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0
    assert f"Tautomer 1 | {ENOL} | score 0.8" in result.output
    assert f"\n\nTautomer 2 | {KETO} | score 0.43" in result.output
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out_t01.txt", "out_t02.txt"]
