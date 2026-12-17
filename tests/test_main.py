import importlib.util
import itertools
import logging
import sys
import types
from pathlib import Path

import networkx as nx
import pytest
import numpy as np

from rdkit import Chem, rdBase, RDLogger


def load_main_module():
    root = Path(__file__).resolve().parents[1]
    package = types.ModuleType("pkasso")
    package.__path__ = [str(root / "pkasso")]

    predict_pka = types.ModuleType("pkasso.predict_pka")
    class Predictor:
        model_key = "predictor"
        thermodynamic_prediction = "pka"
        standard_free_energy_target_mean = None

    class MolgpkaPredictor(Predictor):
        model_key = "molgpka"

    class ResolvedPredictor:
        def __init__(self, predictor_cls, config):
            self.predictor_cls = predictor_cls
            self.config = config

    def resolve_models(model, *, nthreads=0):
        if model != {"molgpka": {}}:
            raise ValueError(f"Unsupported test model: {model}")
        return (ResolvedPredictor(MolgpkaPredictor, None),)

    predict_pka.ModelInput = dict
    predict_pka.Predictor = Predictor
    predict_pka.MolgpkaPredictor = MolgpkaPredictor
    predict_pka.ResolvedPredictor = ResolvedPredictor
    predict_pka.ThermodynamicPredictionMode = str
    predict_pka.resolve_models = resolve_models

    postprocess = types.ModuleType("pkasso.postprocess")
    postprocess.Molecule = type("Molecule", (), {})
    postprocess.Scan = type("Scan", (), {"__init__": lambda self, *args, **kwargs: None})
    postprocess.combine_results = lambda *args, **kwargs: None

    transitions = types.ModuleType("pkasso.transitions")
    transitions.calc_freqs_from_states = lambda *args, **kwargs: None
    transitions.calc_state_diffs = lambda *args, **kwargs: None
    transitions.calc_state_pH_dependent_free_energies = (
        lambda standard_free_energies, state_vecs, pH, target_mean:
        np.asarray(standard_free_energies, dtype=np.float64)
        + np.array([np.sum(state_vec - 1) for state_vec in state_vecs]) * np.log(10) * (pH - target_mean)
    )
    transitions.calc_populations = lambda Gs: np.exp(-Gs) / np.sum(np.exp(-Gs))

    coupling = types.ModuleType("pkasso.coupling")
    coupling.compare_pkas = lambda *args, **kwargs: None
    coupling.compare_free_energies = lambda indices, *args, **kwargs: np.zeros(len(indices), dtype=np.float64)
    coupling.construct_free_energy_coupling_weight_matrix = (
        lambda indices, *args, **kwargs: np.zeros((len(indices), len(indices)), dtype=np.float64)
    )
    coupling.construct_coupling_weight_matrix = (
        lambda indices, *args, **kwargs: np.zeros((len(indices), len(indices)), dtype=np.float64)
    )
    coupling.find_coupled_sites = lambda *args, **kwargs: []
    def construct_state_vectors_single(indices, q_options):
        state_vecs = [np.ones(len(indices), dtype=np.int64)]
        for rel_idx, qs in enumerate(q_options):
            for q in (0, 2):
                if qs[q] == 1:
                    state_vec = np.ones(len(indices), dtype=np.int64)
                    state_vec[rel_idx] = q
                    state_vecs.append(state_vec)
        return state_vecs

    def construct_state_vectors_coupling(indices, q_options):
        state_vecs = construct_state_vectors_single(indices, q_options)
        state_vecs_by_str = {"".join(str(int(q)) for q in state_vec): state_vec for state_vec in state_vecs}
        for state_vec0, state_vec1 in itertools.combinations(state_vecs[1:], 2):
            changed0 = np.where(state_vec0 != 1)[0]
            changed1 = np.where(state_vec1 != 1)[0]
            if len(changed0) == 1 and len(changed1) == 1 and changed0[0] != changed1[0]:
                state_vec = np.ones(len(indices), dtype=np.int64)
                state_vec[changed0[0]] = state_vec0[changed0[0]]
                state_vec[changed1[0]] = state_vec1[changed1[0]]
                state_vecs_by_str.setdefault("".join(str(int(q)) for q in state_vec), state_vec)
        return list(state_vecs_by_str.values())

    coupling.construct_state_vectors_single = construct_state_vectors_single
    coupling.construct_state_vectors_coupling = construct_state_vectors_coupling

    old_modules = {
        name: sys.modules.get(name)
        for name in (
            "pkasso",
            "pkasso.coupling",
            "pkasso.main",
            "pkasso.predict_pka",
            "pkasso.postprocess",
            "pkasso.transitions",
        )
    }

    sys.modules["pkasso"] = package
    sys.modules["pkasso.coupling"] = coupling
    sys.modules["pkasso.predict_pka"] = predict_pka
    sys.modules["pkasso.postprocess"] = postprocess
    sys.modules["pkasso.transitions"] = transitions

    spec = importlib.util.spec_from_file_location(
        "pkasso.main",
        root / "pkasso" / "main.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["pkasso.main"] = module
    spec.loader.exec_module(module)

    for name, old_module in old_modules.items():
        if old_module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = old_module

    return module


main = load_main_module()


def test_preprocess_resets_native_rdkit_debug_logging(capfd):
    original_log_status = rdBase.LogStatus()
    RDLogger.EnableLog("rdApp.*")

    try:
        main.preprocess("CC.O", tautomer_model=None)
        log_status = rdBase.LogStatus()
        captured = capfd.readouterr()
    finally:
        for line in original_log_status.splitlines():
            channel, status = line.split(":")
            if status == "enabled":
                RDLogger.EnableLog(channel)
            else:
                RDLogger.DisableLog(channel)

    assert "rdApp.debug:disabled" in log_status
    assert "rdApp.info:disabled" in log_status
    assert "rdApp.warning:enabled" in log_status
    assert "rdApp.error:enabled" in log_status
    assert "Running LargestFragmentChooser" not in captured.err


def test_pkasso_uses_top_level_nthreads_for_runtime_configuration(monkeypatch):
    configured = []
    resolved = []

    monkeypatch.setattr(main, "configure_torch_threads", configured.append)

    def resolve_models(model, *, nthreads):
        resolved.append((model, nthreads))
        return (main.ResolvedPredictor(main.MolgpkaPredictor, None),)

    monkeypatch.setattr(main, "resolve_models", resolve_models)

    pk = main.pKasso("C", nthreads=3)

    assert pk.nthreads == 3
    assert configured == [3]
    assert resolved == [({"molgpka": {}}, 3)]


def test_default_combined_free_energy_cutoff_is_30():
    pk = main.pKasso("C")

    assert pk.free_energy_cutoff_combined == 30.0


def test_pkasso_rejects_obsolete_device_keyword():
    with pytest.raises(TypeError, match="unexpected keyword argument 'device'"):
        main.pKasso("C", device="cpu")


def test_pkasso_rejects_obsolete_expert_combination_keyword():
    with pytest.raises(TypeError, match="unexpected keyword argument 'expert_combination'"):
        main.pKasso("C", expert_combination="product_of_experts")


# @pytest.mark.parametrize(
#     ("smiles_raw","net_charge"),
#     [
#         (r"CCCCC(=O)O", 0),
#         (r"CCCCC(=O)[O-]", 0),
#         (r"[NH3+]CCCCC", 0),
#         (r"[N+](C)(C)(C)(C)", 1),
#         (r"CCCCC", 0),
#     ],
# )
# def test_preprocess(smiles_raw,net_charge):

#     mol, exclude_base_indices, exclude_acid_indices, phosphate_ohs = main.preprocess(smiles_raw,verbose=False)
#     qs = [at.GetFormalCharge() for at in mol.GetAtoms()]
#     print(qs)
#     for at_idx, q in enumerate(qs):
#         print(at_idx, q)
#         if q != 0:
#             assert (at_idx in exclude_base_indices) and (at_idx in exclude_acid_indices)
#     assert Chem.GetFormalCharge(mol) == net_charge


def test_find_candidate_sites():
    base = [0, 1, 2]
    acid = [0, 3]
    exclude_base_indices = []
    exclude_acid_indices = []
    charged_indices = []
    indices, q_options = main.find_candidate_sites(base, acid, exclude_base_indices, exclude_acid_indices, charged_indices)
    expected_indices = [0, 1, 2, 3]
    expected_q_options = np.array(
        [
            [1, 1, 1],
            [0, 1, 1],
            [0, 1, 1],
            [1, 1, 0],
        ]
    )
    assert (np.allclose(indices, expected_indices)) and (np.allclose(q_options, expected_q_options))


def test_find_candidate_sites_respects_excluded_and_charged_indices():
    base = [0, 1, 2]
    acid = [0, 3]
    indices, q_options = main.find_candidate_sites(
        base,
        acid,
        exclude_base_indices=[1],
        exclude_acid_indices=[0],
        charged_indices=[2],
    )
    expected_indices = [0, 1, 3]
    expected_q_options = np.array(
        [
            [0, 1, 1],
            [0, 1, 0],
            [1, 1, 0],
        ]
    )
    assert (np.allclose(indices, expected_indices)) and (np.allclose(q_options, expected_q_options))


def test_construct_state_vectors():
    q_options = np.array([[1, 0], [1, 1], [0, 1]]).T
    cutoff_states = 100
    state_vecs = main.construct_state_vectors(q_options, cutoff_states)
    print(state_vecs)
    assert np.allclose(state_vecs, np.array([[0, 1], [0, 2], [1, 1], [1, 2]]))
    cutoff_states = 2
    state_vecs = main.construct_state_vectors(q_options, cutoff_states)
    assert state_vecs == []
    # assert False


def test_count_state_combinations():
    q_options = np.array(
        [
            [0, 1, 1],
            [1, 1, 1],
            [0, 1, 0],
        ]
    )
    assert main.count_state_combinations(q_options) == 6


def test_setup_returns_processed_input_space_when_site_limit_exceeded(monkeypatch, caplog):
    class TooManySitesPredictor:
        def exclude_sites(self):
            return [], []

        def pred_acid_ids(self):
            return [1]

        def pred_base_ids(self):
            return [2]

        def pred_acid(self):
            return {1: 4.0}

        def pred_base(self):
            return {2: 8.0}

    pk = main.pKasso(
        "CCN",
        total_max_sites=1,
        tautomer_model=None,
    )
    predictor = TooManySitesPredictor()
    monkeypatch.setattr(pk, "pka_predictor", lambda mol, context=None: predictor)

    with caplog.at_level(logging.WARNING, logger=main.logger.name):
        pk._setup()

    assert pk.indices0 == []
    assert pk.q_options0.shape == (0, 3)
    assert pk.primary_context.indices0 == []
    assert pk.primary_context.q_options0 is not None
    assert pk.primary_context.q_options0.shape == (0, 3)
    assert pk.index_space0.indices == []
    assert pk.index_space0.q_options.shape == (0, 3)
    assert pk.primary_context.clusters == []
    assert "Returning processed input molecule" in caplog.text

    distribution = pk._calc_microstates(7.0)

    assert distribution.state_strs == [""]
    assert distribution.state_freqs.tolist() == [1.0]
    assert Chem.MolToSmiles(distribution.mols_lib[""]) == Chem.MolToSmiles(pk.mol0)


def test_scan_collects_distributions_without_preparing_molecule_output():
    pk = main.pKasso.__new__(main.pKasso)
    prep_calls = []

    def calc_microstates(pH):
        return types.SimpleNamespace(
            pH=pH,
            net_charge=0.0,
            net_charge_sigma=None,
            freqs_macro={0: 1.0},
            freqs_macro_samples=None,
            state_strs=["1"],
            state_freqs=np.array([1.0], dtype=np.float64),
            state_freqs_sigmas=None,
            state_freq_samples=None,
        )

    def prep_single_output(distribution):
        prep_calls.append(distribution.pH)
        return f"molecule-{distribution.pH}"

    pk._calc_microstates = calc_microstates
    pk.prep_single_output = prep_single_output

    distribution = pk._scan_pH(np.array([7.0, 7.5], dtype=np.float64))

    assert sorted(distribution.microstate_distributions) == [7.0, 7.5]
    assert distribution.microstate_distributions[7.0].pH == 7.0
    assert distribution.microstate_distributions[7.5].pH == 7.5
    assert prep_calls == []
    assert np.all(np.isnan(distribution.net_charge_sigmas))


def test_run_acid_base_calcs_passes_source_mol_to_half_neutralized_predictors():
    calls = []

    class ChargeRecordingPredictor:
        thermodynamic_prediction = "pka"
        opposite_charge_influence = False

        def __init__(self, mol):
            self.mol = mol

        def pred_base(self):
            calls.append(
                (
                    "base",
                    Chem.GetFormalCharge(self.mol),
                    Chem.GetFormalCharge(self.source_mol),
                )
            )
            return {}

        def pred_acid(self):
            calls.append(
                (
                    "acid",
                    Chem.GetFormalCharge(self.mol),
                    Chem.GetFormalCharge(self.source_mol),
                )
            )
            return {}

    pk = main.pKasso("CO", tautomer_model=None)
    context = main.PredictorContext(predictor_cls=ChargeRecordingPredictor)
    space = main.ProtonationIndexSpace(
        indices=[1, 2],
        q_options=np.array(
            [
                [0, 1, 0],
                [1, 1, 0],
            ],
            dtype=np.int64,
        ),
        mols_lib={
            "10": Chem.MolFromSmiles("C[O-]"),
            "11": Chem.MolFromSmiles("CO"),
        },
    )

    pk.run_acid_base_calcs(
        space,
        state_strs=["10"],
        state_vecs=[np.array([1, 0], dtype=np.int64)],
        context=context,
    )

    assert calls == [
        ("base", 0, -1),
        ("acid", -1, -1),
    ]


def test_screen_clusters_skips_coupling_when_full_state_space_fits(monkeypatch):
    q_options = np.array(
        [
            [0, 1, 1],
            [1, 1, 1],
        ],
        dtype=np.int64,
    )
    pk = main.pKasso("CC", cutoff_states=6)

    def coupling_assay_weights(*args, **kwargs):
        raise AssertionError("coupling assay should be skipped")

    monkeypatch.setattr(pk, "coupling_assay_weights", coupling_assay_weights)

    assert pk.screen_clusters([1, 2], q_options) == [[0, 1]]


def test_screen_clusters_runs_coupling_when_full_state_space_exceeds_cutoff(monkeypatch):
    q_options = np.array(
        [
            [0, 1, 1],
            [1, 1, 1],
        ],
        dtype=np.int64,
    )
    pk = main.pKasso("CC", cutoff_states=5)
    calls = []

    def coupling_assay_weights(indices, q_options, context=None):
        calls.append((indices, q_options.copy(), context))
        return np.zeros((len(indices), len(indices)), dtype=np.float64)

    def coupling_weights_to_graph(coupling_weights, coupling_cutoff, nodes=None):
        graph = nx.Graph()
        graph.add_nodes_from(range(coupling_weights.shape[0]) if nodes is None else nodes)
        return graph

    monkeypatch.setattr(pk, "coupling_assay_weights", coupling_assay_weights)
    monkeypatch.setattr(main.coupling, "coupling_weights_to_graph", coupling_weights_to_graph, raising=False)

    assert pk.screen_clusters([1, 2], q_options) == [[0], [1]]
    assert len(calls) == 1
    assert calls[0][0] == [1, 2]
    assert np.array_equal(calls[0][1], q_options)


def test_screen_clusters_decouples_phosphate_groups_after_coupling(monkeypatch):
    mol = Chem.MolFromSmiles("CCOP(=O)(O)O")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)

    _, phosphate_groups = main.special_cases.has_phosphate(mol)
    phosphate_ohs = next(iter(phosphate_groups.values()))
    indices = [1, *phosphate_ohs]
    q_options = np.tile(np.array([[1, 1, 0]], dtype=np.int64), (len(indices), 1))

    pk = main.pKasso("CCOP(=O)(O)O", cutoff_states=100)
    pk.mol0 = mol
    calls = []

    def coupling_assay_weights(indices_arg, q_options_arg, context=None):
        calls.append((indices_arg, q_options_arg.copy(), context))
        weights = np.ones((len(indices_arg), len(indices_arg)), dtype=np.float64)
        np.fill_diagonal(weights, 0.0)
        return weights

    def coupling_weights_to_graph(coupling_weights, coupling_cutoff, nodes=None):
        graph = nx.Graph()
        graph.add_nodes_from(range(coupling_weights.shape[0]) if nodes is None else nodes)
        for idx, i in enumerate(graph.nodes):
            for j in list(graph.nodes)[idx + 1:]:
                if max(coupling_weights[i, j], coupling_weights[j, i]) >= coupling_cutoff:
                    graph.add_edge(i, j)
        return graph

    monkeypatch.setattr(pk, "coupling_assay_weights", coupling_assay_weights)
    monkeypatch.setattr(main.coupling, "coupling_weights_to_graph", coupling_weights_to_graph, raising=False)

    assert pk.screen_clusters(indices, q_options) == [[0], list(range(1, len(indices)))]
    assert len(calls) == 1


def test_screen_clusters_does_not_decouple_phosphates_for_non_molgpka_context(monkeypatch):
    class OtherPredictor(main.Predictor):
        pass

    mol = Chem.MolFromSmiles("CCOP(=O)(O)O")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)

    _, phosphate_groups = main.special_cases.has_phosphate(mol)
    phosphate_ohs = next(iter(phosphate_groups.values()))
    indices = [1, *phosphate_ohs]
    q_options = np.tile(np.array([[1, 1, 0]], dtype=np.int64), (len(indices), 1))

    pk = main.pKasso("CCOP(=O)(O)O", cutoff_states=100)
    pk.mol0 = mol
    context = main.PredictorContext(predictor_cls=OtherPredictor)

    def coupling_assay_weights(*args, **kwargs):
        raise AssertionError("coupling assay should be skipped")

    monkeypatch.setattr(pk, "coupling_assay_weights", coupling_assay_weights)

    assert pk.screen_clusters(indices, q_options, context=context) == [list(range(len(indices)))]


def test_combine_expert_energies_treats_supported_pruned_state_as_zero(caplog):
    space = main.ProtonationIndexSpace(
        indices=[1, 2],
        q_options=np.array([[1, 1, 0], [1, 1, 0]], dtype=np.int64),
    )
    raw_a = main.RawMicrostateEnergies(
        index_space=space,
        pH=7.0,
        state_strs=["00", "01", "11"],
        state_vecs=[np.array([0, 0]), np.array([0, 1]), np.array([1, 1])],
        Gs=np.array([0.0, 3.0, 2.0]),
    )
    raw_b = main.RawMicrostateEnergies(
        index_space=space,
        pH=7.0,
        state_strs=["10", "11", "00"],
        state_vecs=[np.array([1, 0]), np.array([1, 1]), np.array([0, 0])],
        Gs=np.array([3.0, 5.0, 1.0]),
    )

    with caplog.at_level(logging.DEBUG, logger=main.logger.name):
        combined = main.combine_expert_energies([raw_a, raw_b])

    assert combined.state_strs == ["00", "01", "11"]
    assert combined.Gs.tolist() == pytest.approx([0.0, 3.04742587, 3.0])
    assert combined.expert_state_freqs is not None
    assert combined.expert_state_freqs[0] == pytest.approx(
        main.calc_populations(np.array([0.0, 3.0, 2.0]))
    )
    expected_second = np.zeros(3)
    expected_second[[0, 2]] = main.calc_populations(np.array([1.0, 5.0]))
    assert combined.expert_state_freqs[1] == pytest.approx(expected_second)
    assert "Treating supported states ['01']" in caplog.text


def test_combine_expert_energies_falls_back_to_first_model_without_shared_state(caplog):
    space = main.ProtonationIndexSpace(
        indices=[1],
        q_options=np.array([[1, 1, 0]], dtype=np.int64),
    )
    raw_a = main.RawMicrostateEnergies(
        index_space=space,
        pH=7.0,
        state_strs=["0"],
        state_vecs=[np.array([0])],
        Gs=np.array([0.0]),
    )
    raw_b = main.RawMicrostateEnergies(
        index_space=space,
        pH=7.0,
        state_strs=["1"],
        state_vecs=[np.array([1])],
        Gs=np.array([0.0]),
    )

    with caplog.at_level(logging.INFO, logger=main.logger.name):
        combined = main.combine_expert_energies([raw_a, raw_b])

    assert "Falling back to the first model provided" in caplog.text
    assert combined.index_space is space
    assert combined.state_strs == ["0"]
    assert combined.state_vecs[0].tolist() == [0]
    assert combined.Gs.tolist() == pytest.approx([0.0])
    assert combined.expert_state_freqs is None


def test_complete_expert_populations_drive_microstate_and_macro_uncertainty():
    space = main.ProtonationIndexSpace(
        indices=[1],
        q_options=np.array([[1, 1, 0]], dtype=np.int64),
        mols_lib={
            "0": Chem.MolFromSmiles("[NH2-]"),
            "1": Chem.MolFromSmiles("N"),
        },
    )
    raw_a = main.RawMicrostateEnergies(
        index_space=space,
        pH=7.0,
        state_strs=["0", "1"],
        state_vecs=[np.array([0]), np.array([1])],
        Gs=np.array([0.0, 2.0]),
    )
    raw_b = main.RawMicrostateEnergies(
        index_space=space,
        pH=7.0,
        state_strs=["0", "1"],
        state_vecs=[np.array([0]), np.array([1])],
        Gs=np.array([0.0, 1.0]),
    )
    expected_expert_freqs = np.array([
        main.calc_populations(np.array([0.0, 2.0])),
        main.calc_populations(np.array([0.0, 1.0])),
    ])

    pk = main.pKasso.__new__(main.pKasso)
    pk.index_space0 = space
    pk.expert_weights = None
    pk.construct_mols = lambda *_args: None

    distribution = pk._finalize_microstates([raw_a, raw_b])

    assert distribution.state_freq_samples == pytest.approx(expected_expert_freqs)
    assert distribution.state_freqs_sigmas == pytest.approx(
        np.std(expected_expert_freqs, axis=0, ddof=1)
    )
    expert_net_charges = -expected_expert_freqs[:, 0]
    assert distribution.net_charge_sigma == pytest.approx(
        np.std(expert_net_charges, ddof=1)
    )
    assert distribution.freqs_macro_samples is not None


def test_supported_pruned_state_keeps_population_uncertainty():
    space = main.ProtonationIndexSpace(
        indices=[1],
        q_options=np.array([[1, 1, 0]], dtype=np.int64),
        mols_lib={
            "0": Chem.MolFromSmiles("[NH2-]"),
            "1": Chem.MolFromSmiles("N"),
        },
    )
    raw_a = main.RawMicrostateEnergies(
        index_space=space,
        pH=7.0,
        state_strs=["0", "1"],
        state_vecs=[np.array([0]), np.array([1])],
        Gs=np.array([0.0, 2.0]),
    )
    raw_b = main.RawMicrostateEnergies(
        index_space=space,
        pH=7.0,
        state_strs=["0"],
        state_vecs=[np.array([0])],
        Gs=np.array([0.0]),
    )
    pk = main.pKasso.__new__(main.pKasso)
    pk.index_space0 = space
    pk.expert_weights = None
    pk.construct_mols = lambda *_args: None

    distribution = pk._finalize_microstates([raw_a, raw_b])

    assert distribution.state_freq_samples is not None
    assert distribution.state_freq_samples[1] == pytest.approx([1.0, 0.0])
    assert distribution.state_freqs_sigmas is not None
    assert distribution.net_charge_sigma is not None
    assert distribution.freqs_macro_samples is not None


def test_unsupported_expert_state_disables_all_population_uncertainty(caplog):
    primary_space = main.ProtonationIndexSpace(
        indices=[1],
        q_options=np.array([[1, 1, 0]], dtype=np.int64),
        mols_lib={
            "0": Chem.MolFromSmiles("[NH2-]"),
            "1": Chem.MolFromSmiles("N"),
        },
    )
    secondary_space = main.ProtonationIndexSpace(
        indices=[1],
        q_options=np.array([[0, 1, 0]], dtype=np.int64),
    )
    raw_a = main.RawMicrostateEnergies(
        index_space=primary_space,
        pH=7.0,
        state_strs=["0", "1"],
        state_vecs=[np.array([0]), np.array([1])],
        Gs=np.array([0.0, 2.0]),
    )
    raw_b = main.RawMicrostateEnergies(
        index_space=secondary_space,
        pH=7.0,
        state_strs=["1"],
        state_vecs=[np.array([1])],
        Gs=np.array([0.0]),
    )
    pk = main.pKasso.__new__(main.pKasso)
    pk.index_space0 = primary_space
    pk.expert_weights = None
    pk.construct_mols = lambda *_args: None

    with caplog.at_level(logging.WARNING, logger=main.logger.name):
        distribution = pk._finalize_microstates([raw_a, raw_b])

    assert "Microstate 0" in caplog.text
    assert "unsupported by expert 2" in caplog.text
    assert distribution.state_freq_samples is None
    assert distribution.state_freqs_sigmas is None
    assert distribution.net_charge_sigma is None
    assert distribution.freqs_macro_samples is None


def test_combine_expert_energies_pads_different_index_spaces_with_neutral_state():
    space_a = main.ProtonationIndexSpace(
        indices=[1],
        q_options=np.array([[1, 1, 0]], dtype=np.int64),
    )
    space_b = main.ProtonationIndexSpace(
        indices=[2],
        q_options=np.array([[1, 1, 0]], dtype=np.int64),
    )
    raw_a = main.RawMicrostateEnergies(
        index_space=space_a,
        pH=7.0,
        state_strs=["0", "1"],
        state_vecs=[np.array([0]), np.array([1])],
        Gs=np.array([2.0, 0.0]),
    )
    raw_b = main.RawMicrostateEnergies(
        index_space=space_b,
        pH=7.0,
        state_strs=["0", "1"],
        state_vecs=[np.array([0]), np.array([1])],
        Gs=np.array([3.0, 1.0]),
    )

    combined = main.combine_expert_energies([raw_a, raw_b])

    assert combined.index_space.indices == [1, 2]
    assert combined.index_space.q_options.tolist() == [[1, 1, 0], [1, 1, 0]]
    assert combined.state_strs == ["01", "11"]
    assert combined.Gs.tolist() == pytest.approx([2.0, 0.0])


def test_bind_combined_context_space_uses_union_of_predictor_indices():
    pk = main.pKasso("CC", tautomer_model=None)
    context_a = main.PredictorContext(predictor_cls=main.MolgpkaPredictor)
    context_a.indices0 = [2]
    context_a.q_options0 = np.array([[1, 1, 0]], dtype=np.int64)
    context_a.clusters = [[0]]
    context_b = main.PredictorContext(predictor_cls=main.MolgpkaPredictor)
    context_b.indices0 = [1]
    context_b.q_options0 = np.array([[0, 1, 1]], dtype=np.int64)
    context_b.clusters = [[0]]
    pk.predictor_contexts = [context_a, context_b]
    pk.primary_context = context_a

    pk._bind_combined_context_space()

    assert pk.indices0 == [1, 2]
    assert pk.q_options0.tolist() == [[0, 1, 1], [1, 1, 0]]
    assert pk.index_space0.indices == [1, 2]


def test_relevant_states_are_named_in_scan_order():
    pk = main.pKasso("N", tautomer_model=None)
    pk.index_space0 = main.ProtonationIndexSpace(
        indices=[],
        q_options=np.empty((0, 3), dtype=np.int64),
        mols_lib={
            state: Chem.MolFromSmiles(smiles)
            for state, smiles in {
                "0": "N",
                "1": "[NH2-]",
                "2": "[NH4+]",
            }.items()
        },
    )
    state_freqs = {
        "0": np.array([0.1, 0.2, 0.8]),
        "1": np.array([0.8, 0.2, 0.1]),
        "2": np.array([0.2, 0.8, 0.2]),
    }

    state_strs, _, _, mols, _, _ = pk.calc_relevant_states(state_freqs)

    assert state_strs == ["1", "2", "0"]
    assert [mol.GetProp("_Name") for mol in mols] == [
        "1 (-1)",
        "2 (+1)",
        "3 (+0)",
    ]


def test_scan_highlights_only_sites_in_final_numbered_states():
    pk = main.pKasso("NCO", tautomer_model=None)
    pk.index_space0 = main.ProtonationIndexSpace(
        indices=[1, 3],
        q_options=np.array([[0, 1, 1], [1, 1, 0]]),
        mols_lib={
            "11": Chem.MolFromSmiles("[NH2:1]C[OH:3]"),
            "21": Chem.MolFromSmiles("[NH3+:1]C[OH:3]"),
            "10": Chem.MolFromSmiles("[NH2:1]C[O-:3]"),
        },
    )
    freqs = {"11": np.array([0.9, 0.1]), "21": np.array([0.08, 0.88]), "10": np.array([0.02, 0.02])}
    states, _, _, mols, discarded, _ = pk.calc_relevant_states(freqs, max_states=2)

    assert states == ["11", "21"]
    assert len(discarded) == 1
    for mol in mols:
        assert [atom.GetIdx() for atom in mol.GetAtoms() if atom.HasProp("_TitrationSite")] == [0]


def test_state_is_plot_relevant_when_any_expert_population_exceeds_cutoff():
    pk = main.pKasso("N", tautomer_model=None)
    pk.index_space0 = main.ProtonationIndexSpace(
        indices=[],
        q_options=np.empty((0, 3), dtype=np.int64),
        mols_lib={
            "0": Chem.MolFromSmiles("N"),
            "1": Chem.MolFromSmiles("[NH2-]"),
        },
    )
    state_freqs = {
        "0": np.array([0.995, 0.995]),
        "1": np.array([0.005, 0.005]),
    }
    expert_max_freqs = {
        "0": np.array([0.995, 0.8]),
        "1": np.array([0.005, 0.2]),
    }

    state_strs, _, _, _, not_relevant, _ = pk.calc_relevant_states(
        state_freqs,
        state_freqs_expert_max_all=expert_max_freqs,
    )

    assert set(state_strs) == {"0", "1"}
    assert not not_relevant


def test_macro_pka_uncertainty_requires_complete_expert_trajectories():
    pHs = np.array([6.0, 7.0], dtype=np.float64)
    complete = {
        0: np.array([0.8, 0.7]),
        1: np.array([0.2, 0.3]),
    }

    assert main.combine_pkas_macro_sigmas(pHs, [complete, {}]) == {}


def test_macro_pka_uncertainty_uses_complete_expert_trajectories():
    pHs = np.array([6.0, 7.0], dtype=np.float64)
    samples = [
        {
            0: np.array([0.8, 0.6]),
            1: np.array([0.2, 0.4]),
        },
        {
            0: np.array([0.4, 0.2]),
            1: np.array([0.6, 0.8]),
        },
    ]
    expert_pkas = [
        main.combine_pkas_macro(
            pHs,
            [
                {q: float(freqs[expert_idx]) for q, freqs in sample.items()}
                for sample in samples
            ],
        )[0]
        for expert_idx in range(2)
    ]

    sigmas = main.combine_pkas_macro_sigmas(pHs, samples)

    assert sigmas[0] == pytest.approx(np.std(expert_pkas, ddof=1))


def test_macro_pka_uncertainty_skips_expert_with_zero_macrostate_population():
    pHs = np.array([6.0, 7.0], dtype=np.float64)
    samples = [
        {
            0: np.array([0.8, 0.0]),
            1: np.array([0.2, 1.0]),
        },
        {
            0: np.array([0.4, 0.0]),
            1: np.array([0.6, 1.0]),
        },
    ]

    assert main.combine_pkas_macro_sigmas(pHs, samples) == {}


def test_process_cluster_uses_batched_standard_free_energies_for_unipka_path():
    mol = Chem.MolFromSmiles("N")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)

    calls = []

    class StandardFreeEnergyPredictor(main.Predictor):
        thermodynamic_prediction = "standard_free_energy"
        standard_free_energy_target_mean = 6.0

        @classmethod
        def predict_standard_free_energies(cls, mols, *, config=None):
            calls.append([mol.GetProp("_Name") for mol in mols])
            return [0.0 for _ in mols]

    pk = main.pKasso(
        "N",
        tautomer_model=None,
    )
    pk.resolved_predictors = (
        main.ResolvedPredictor(StandardFreeEnergyPredictor, None),
    )
    pk.mol0 = mol
    space = main.ProtonationIndexSpace(
        indices=[1],
        q_options=np.array([[1, 1, 1]], dtype=np.int64),
    )

    raw = pk.process_cluster(space, pH=7.0, free_energy_cutoff_individual=np.inf, max_states_individual=10)
    dist = pk._finalize_microstates(raw)
    freqs_by_state = dict(zip(dist.state_strs, dist.state_freqs))

    assert calls == [["0", "1", "2"]]
    assert freqs_by_state["0"] > freqs_by_state["1"] > freqs_by_state["2"]
    assert np.sum(dist.state_freqs) == pytest.approx(1.0)


def test_process_cluster_can_use_standard_free_energy_predictor_class():
    mol = Chem.MolFromSmiles("N")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)

    calls = []

    class StandardFreeEnergyPredictor(main.Predictor):
        thermodynamic_prediction = "standard_free_energy"
        standard_free_energy_target_mean = 6.0

        @classmethod
        def predict_standard_free_energies(cls, mols, *, config=None):
            calls.append(([mol.GetProp("_Name") for mol in mols], config.target_mean))
            return [0.0 for _ in mols]

    pk = main.pKasso(
        "N",
        tautomer_model=None,
    )
    pk.resolved_predictors = (
        main.ResolvedPredictor(
            StandardFreeEnergyPredictor,
            types.SimpleNamespace(target_mean=6.0),
        ),
    )
    pk.mol0 = mol
    space = main.ProtonationIndexSpace(
        indices=[1],
        q_options=np.array([[1, 1, 1]], dtype=np.int64),
    )

    pk.process_cluster(space, pH=7.0, free_energy_cutoff_individual=np.inf, max_states_individual=10)

    assert calls == [(["0", "1", "2"], 6.0)]


def test_coupling_assay_weights_batches_double_states_for_unipka_path():
    mol = Chem.MolFromSmiles("NCCN")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)

    calls = []

    class StandardFreeEnergyPredictor(main.Predictor):
        thermodynamic_prediction = "standard_free_energy"
        standard_free_energy_target_mean = 6.457855284082695

        @classmethod
        def predict_standard_free_energies(cls, mols, *, config=None):
            calls.append([mol.GetProp("_Name") for mol in mols])
            return [0.0 for _ in mols]

    pk = main.pKasso(
        "NCCN",
        tautomer_model=None,
    )
    pk.resolved_predictors = (
        main.ResolvedPredictor(StandardFreeEnergyPredictor, None),
    )
    pk.mol0 = mol
    pk.initialize_paths_models_libs()

    weights = pk.coupling_assay_weights(
        [1, 4],
        np.array(
            [
                [0, 1, 1],
                [0, 1, 1],
            ],
            dtype=np.int64,
        ),
    )

    assert calls == [["11", "21", "12", "22"]]
    assert weights.shape == (2, 2)

def test_split_cluster_preserves_explicit_max_cut_edges_through_recursion(monkeypatch):
    q_options = np.ones((4, 3), dtype=np.int64)
    weights = np.zeros((4, 4), dtype=np.float64)
    seen_max_cut_edges = []

    def coupling_weights_to_graph(coupling_weights, coupling_cutoff, nodes=None):
        graph = nx.Graph()
        graph.add_nodes_from([0, 1, 2, 3] if nodes is None else nodes)
        for edge in ((0, 1), (2, 3)):
            if all(node in graph for node in edge):
                graph.add_edge(*edge)
        return graph

    def find_best_penalty_limited_split(graph, coupling_weights, cluster_state_count, max_cut_edges, coupling_cutoff):
        seen_max_cut_edges.append(max_cut_edges)
        return []

    monkeypatch.setattr(main.coupling, "coupling_weights_to_graph", coupling_weights_to_graph, raising=False)
    monkeypatch.setattr(main.coupling, "find_best_penalty_limited_split", find_best_penalty_limited_split, raising=False)

    pk = main.pKasso("CC", cutoff_states=2, max_cut_edges=1)
    pk.split_cluster_by_coupling_penalty([0, 1, 2, 3], q_options, weights, 0.1, max_cut_edges=2)

    assert seen_max_cut_edges == [2, 2]


@pytest.mark.parametrize(
    ("smiles_raw", "net_charge"),
    [
        (r"NCCCCC", 1),
        (r"NCCCCCN", 2),
        (r"CCCCCO", -1),
        (r"NCCCCCO", 0),
        (r"Nc1ccc(O)cc1", 0),
        (r"Nc1ccc(N)cc1", 2),
    ],
)
def test_construct_mol(smiles_raw, net_charge):
    mol = Chem.MolFromSmiles(smiles_raw)

    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)

    indices = []
    state_vec = []

    for atom in mol.GetAtoms():
        s = atom.GetSymbol()
        map_idx = atom.GetAtomMapNum()
        if s == "N":
            indices.append(map_idx)
            state_vec.append(2)
        elif s == "O":
            indices.append(map_idx)
            state_vec.append(0)
    state_vec = np.array(state_vec)
    mol_cand = main.construct_mol(mol, indices, state_vec)
    assert Chem.GetFormalCharge(mol_cand) == net_charge


@pytest.mark.parametrize(
    ("smiles_raw", "expected_hydrogens"),
    [
        ("CN(C)C", 1),
        ("CN", 3),
        ("c1ccncc1", 1),
    ],
)
def test_construct_mol_protonation_adds_hydrogen_without_radical(
    smiles_raw,
    expected_hydrogens,
):
    mol = Chem.MolFromSmiles(smiles_raw)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)

    nitrogen = next(atom for atom in mol.GetAtoms() if atom.GetSymbol() == "N")
    mol_cand = main.construct_mol(
        mol,
        [nitrogen.GetAtomMapNum()],
        np.array([2], dtype=np.int64),
    )
    protonated_nitrogen = next(
        atom for atom in mol_cand.GetAtoms() if atom.GetSymbol() == "N"
    )

    assert protonated_nitrogen.GetFormalCharge() == 1
    assert protonated_nitrogen.GetTotalNumHs() == expected_hydrogens
    assert protonated_nitrogen.GetNumRadicalElectrons() == 0


def test_stereochemistry_relaxation_preserves_compatible_carbon_centres():
    smiles = (
        "C=C[C@H]1C[N@@]2CC[C@H]1C[C@@H]2[C@@H](OC(=O)OCC)"
        "c1ccnc2ccc(OC)cc12"
    )
    mol, _ = main.preprocess(smiles, tautomer_model=None)
    nitrogen = next(
        atom
        for atom in mol.GetAtoms()
        if atom.GetSymbol() == "N" and not atom.GetIsAromatic()
    )
    nitrogen_map_idx = nitrogen.GetAtomMapNum()
    protonated = main.construct_mol(
        mol,
        [nitrogen_map_idx],
        np.array([2], dtype=np.int64),
    )

    relaxed = main.relax_stereochemistry_for_embedding(
        protonated,
        {nitrogen_map_idx},
    )

    specified_carbons = [
        atom
        for atom in relaxed.GetAtoms()
        if atom.GetAtomicNum() == 6
        and atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
    ]
    relaxed_nitrogen = next(
        atom for atom in relaxed.GetAtoms() if atom.GetAtomMapNum() == nitrogen_map_idx
    )

    assert len(specified_carbons) == 4
    assert relaxed_nitrogen.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED
    assert relaxed_nitrogen.GetFormalCharge() == 1
    assert relaxed_nitrogen.GetTotalNumHs() == 1
    assert relaxed_nitrogen.GetNumRadicalElectrons() == 0
    assert main._can_embed_with_stereochemistry(relaxed)
