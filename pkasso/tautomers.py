from __future__ import annotations

import logging
from itertools import islice
from typing import NamedTuple, TypedDict

from rdkit import Chem, rdBase
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize

logger = logging.getLogger(__name__)

IMIDIC_ACID_PATTERN = Chem.MolFromSmarts("[NX2;!$([N+])]=[CX3]([OX2H1])")
THIOIMIDIC_ACID_PATTERN = Chem.MolFromSmarts("[NX2;!$([N+])]=[CX3]([SX2H1])")
HYDROXAMATE_PATTERN = Chem.MolFromSmarts("[CX3](=[OX1])-[NX3]-[OX2H1]")
HYDROXIMIC_ACID_PATTERN = Chem.MolFromSmarts("[CX3]([OX2H1])=[NX2]-[OX2H1]")

ConformerEnergy = tuple[int, float]

class ScoredTautomerEntry(TypedDict):
    """Store a tautomer and its rule-based ranking data."""

    idx: int
    taut: Chem.Mol
    rdkit_score: int


class TautomerEntry(ScoredTautomerEntry):
    """Store a prepared tautomer and its MMFF ranking data."""

    mol3d: Chem.Mol
    conf_energies: list[ConformerEnergy]
    mmff_energy: float


def has_imidic_acid_amide_tautomer(mol: Chem.Mol) -> bool:
    """Return whether a molecule matches an imidic or thioimidic acid pattern."""

    return bool(mol.HasSubstructMatch(IMIDIC_ACID_PATTERN) or mol.HasSubstructMatch(THIOIMIDIC_ACID_PATTERN))


def has_hydroxamate_tautomer(mol: Chem.Mol) -> bool:
    """Return whether a molecule matches the hydroxamate tautomer pattern."""

    return bool(mol.HasSubstructMatch(HYDROXAMATE_PATTERN))


def has_hydroximic_acid_tautomer(mol: Chem.Mol) -> bool:
    """Return whether a molecule matches the hydroximic acid tautomer pattern."""

    return bool(mol.HasSubstructMatch(HYDROXIMIC_ACID_PATTERN))


def rdkit_tautomer_conformers(
    mol: Chem.Mol,
    num_confs: int = 10,
    num_threads: int = 1,
) -> tuple[Chem.Mol, list[ConformerEnergy]] | None:
    """Generate and MMFF-rank conformers for a tautomer."""

    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()

    params.useRandomCoords = False
    params.numThreads = num_threads

    with rdBase.BlockLogs():
        conf_ids = AllChem.EmbedMultipleConfs(
            mol,
            numConfs=num_confs,
            params=params,
        )

        if len(conf_ids) == 0:
            return None

        # MMFF optimization
        mmff_props = AllChem.MMFFGetMoleculeProperties(mol)

        if mmff_props is None:
            return None

        results = AllChem.MMFFOptimizeMoleculeConfs(
            mol,
            numThreads=num_threads,
            mmffVariant="MMFF94s",
        )

    conf_energies: list[ConformerEnergy] = []

    for conf_id, (_, energy) in zip(conf_ids, results):
        conf_energies.append((conf_id, energy))

    conf_energies.sort(key=lambda x: x[1])

    return mol, conf_energies


def _enumerate(mol: Chem.Mol, enumerator: rdMolStandardize.TautomerEnumerator, limit: int) -> list[Chem.Mol]:
    """Use one extra candidate to distinguish exactly at the limit from overflow."""
    enumerator.SetMaxTautomers(limit + 1)
    with rdBase.BlockLogs():
        result = enumerator.Enumerate(mol)
    if len(result) > limit:
        logger.warning("%s exceeds max tautomers %s, using input SMILES %s.", len(result), limit, Chem.MolToSmiles(mol))
        return []
    if result.status != rdMolStandardize.TautomerEnumeratorStatus.Completed:
        logger.warning("Incomplete tautomer enumeration (%s), using input SMILES %s.", result.status, Chem.MolToSmiles(mol))
        return []
    if not result:
        raise ValueError(f"No tautomers enumerated for {Chem.MolToSmiles(mol)}")
    return list(result)


def best_tautomer_smiles(
    smiles: str,
    max_enumerate_tautomers: int = 20,  # max number of tautomers for rdkit
    num_confs: int = 10,  # conformations per tautomer (rdkit)
    score_window: int = 0,  # RDKit score window considered for MMFF ranking
    num_threads: int = 1, # number of threads for rdkit optimizer
) -> str:
    """Return a chemically plausible tautomer SMILES using RDKit and MMFF ranking."""

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return smiles

    enumerator = rdMolStandardize.TautomerEnumerator()
    tautomers = _enumerate(mol, enumerator, max_enumerate_tautomers)
    if not tautomers:
        return smiles
    if len(tautomers) == 1:
        return str(Chem.MolToSmiles(tautomers[0]))

    # ---------------------------------------------------------
    # Stage 1:
    # Score tautomers cheaply before the expensive MMFF ranking step.
    # ---------------------------------------------------------

    ranked: list[ScoredTautomerEntry] = []

    for i, taut in enumerate(tautomers):
        try:
            Chem.AssignStereochemistry(
                taut,
                force=True,
                cleanIt=True,
            )

            ranked.append(
                {
                    "idx": i,
                    "taut": taut,
                    "rdkit_score": enumerator.ScoreTautomer(taut),
                }
            )

        except Exception as e:
            print(f"Skipping tautomer {i}: {e}")

    if len(ranked) == 0:
        return smiles

    # ---------------------------------------------------------
    # Stage 2:
    # RDKit tautomer-score filtering
    # ---------------------------------------------------------

    # Filter for hydroxamate form
    if any(has_hydroxamate_tautomer(entry["taut"]) for entry in ranked):
        ranked = [entry for entry in ranked if not has_hydroximic_acid_tautomer(entry["taut"])]

    if len(ranked) == 0:
        return smiles

    # Filter against imidic acid if not tied with first
    best_rdkit_score = max(entry["rdkit_score"] for entry in ranked)
    ranked = [
        entry
        for entry in ranked
        if (entry["rdkit_score"] == best_rdkit_score or not has_imidic_acid_amide_tautomer(entry["taut"]))
    ]

    if len(ranked) == 0:
        return smiles

    # Reduce list to top scorers (within score_window of best score)
    best_rdkit_score = max(entry["rdkit_score"] for entry in ranked)
    min_candidate_score = best_rdkit_score - score_window
    ranked = [entry for entry in ranked if entry["rdkit_score"] >= min_candidate_score]
    ranked.sort(key=lambda x: -x["rdkit_score"])

    # ---------------------------------------------------------
    # Stage 3:
    # MMFF ranking within the RDKit score window
    # ---------------------------------------------------------

    if len(ranked) == 1:
        return str(Chem.MolToSmiles(ranked[0]["taut"]))

    prepared: list[TautomerEntry] = []

    for entry in ranked:
        try:
            prep = rdkit_tautomer_conformers(
                entry["taut"],
                num_confs=num_confs,
                num_threads=num_threads,
            )

            if prep is None:
                continue

            mol3d, conf_energies = prep

            prepared.append(
                {
                    "idx": entry["idx"],
                    "taut": entry["taut"],
                    "rdkit_score": entry["rdkit_score"],
                    "mol3d": mol3d,
                    "conf_energies": conf_energies,
                    "mmff_energy": conf_energies[0][1],
                }
            )

        except Exception as e:
            print(f"Skipping tautomer {entry['idx']}: {e}")

    prepared.sort(key=lambda x: x["mmff_energy"])

    if len(prepared) == 0:
        return smiles
    else:
        return str(Chem.MolToSmiles(prepared[0]["taut"]))


class SelectedTautomer(NamedTuple):
    smiles: str
    model: str
    score: float | None = None
    fallback: bool = False


def _attentivefp_candidates(mol: Chem.Mol, limit: int) -> list[str]:
    enumerator = rdMolStandardize.TautomerEnumerator()
    # Preserve stereochemistry where the centre or double bond survives the transformation.
    enumerator.SetRemoveSp3Stereo(False)
    enumerator.SetRemoveBondStereo(False)
    candidates = set()
    for tautomer in _enumerate(mol, enumerator, limit):
        smiles = Chem.MolToSmiles(tautomer)
        parsed = Chem.MolFromSmiles(smiles)
        if parsed is None:
            raise ValueError(f"Invalid enumerated tautomer: {smiles}")
        candidates.add(Chem.MolToSmiles(parsed))
    return sorted(candidates)


def _predict_scores(smiles: list[str], device: str) -> list[float]:
    try:
        from tautomerinfer import predict_smiles
    except ModuleNotFoundError as exc:
        if exc.name != "tautomerinfer":
            raise
        raise ModuleNotFoundError("AttentiveFP requires tautomerinfer. Install 'pkasso[tautomer]'.") from exc
    scores: list[float] = predict_smiles(smiles, device=device)
    if len(scores) != len(smiles) or not all(0 <= score <= 1 for score in scores):
        raise ValueError("AttentiveFP returned missing or invalid tautomer scores.")
    return scores


def select_tautomers(
    smiles_list: list[str],
    tautomer_model: str | None,
    *,
    max_enumerate_tautomers: int = 20,
    max_retain_tautomers: int = 1,
    cutoff: float | None = None,
    num_confs: int = 10,
    score_window: int = 0,
    num_threads: int = 1,
    tautomer_device: str = "cpu",
) -> list[list[SelectedTautomer]]:
    """Select independently per standardized input, batching only the neural inference.

    Internally a missing cutoff denotes best-only selection. The public multi-tautomer
    functions translate a disabled stability filter to zero.
    """
    if tautomer_model not in ("rdkit", "attentivefp", None):
        raise ValueError("tautomer_model must be 'rdkit', 'attentivefp' or None.")
    for name, limit in (
        ("max_enumerate_tautomers", max_enumerate_tautomers),
        ("max_retain_tautomers", max_retain_tautomers),
    ):
        if type(limit) is not int or limit < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if tautomer_model is None:
        return [[SelectedTautomer(s, "input")] for s in smiles_list]

    def rdkit_selection(smiles: str, fallback: bool = False) -> SelectedTautomer:
        best = best_tautomer_smiles(smiles, max_enumerate_tautomers, num_confs, score_window, num_threads)
        return SelectedTautomer(best, "rdkit", fallback=fallback)

    if tautomer_model == "rdkit":
        return [[rdkit_selection(s)] for s in smiles_list]

    selections: list[list[SelectedTautomer]] = [[] for _ in smiles_list]
    pending: list[tuple[int, list[str]]] = []
    for i, smiles in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid standardized SMILES: {smiles}")
        if any(atom.GetFormalCharge() for atom in mol.GetAtoms()):
            logger.warning("Residual formal charges after neutralization of %s. Bypassing AttentiveFP for RDKit.", smiles)
            selections[i] = [rdkit_selection(smiles, fallback=True)]
            continue

        candidates = _attentivefp_candidates(mol, max_enumerate_tautomers)
        if not candidates:
            selections[i] = [SelectedTautomer(smiles, "input", fallback=True)]
        elif len(candidates) == 1 and cutoff is None:
            selections[i] = [SelectedTautomer(candidates[0], "attentivefp")]
        else:
            pending.append((i, candidates))

    if not pending:
        return selections

    scores = iter(_predict_scores([s for _, group in pending for s in group], tautomer_device))
    for i, candidates in pending:
        group = zip(islice(scores, len(candidates)), candidates, strict=True)
        ranked = sorted(group, key=lambda item: (-item[0], item[1]))
        best_score, best_smiles = ranked[0]
        if cutoff is not None and best_score < cutoff:
            logger.warning("No tautomer of %s reached cutoff %s. Retaining the highest score.", smiles_list[i], cutoff)
            selections[i] = [SelectedTautomer(best_smiles, "attentivefp", best_score, fallback=True)]
        else:
            selections[i] = [
                SelectedTautomer(smi, "attentivefp", score)
                for score, smi in ranked[:max_retain_tautomers]
                if cutoff is None or score >= cutoff
            ]
    return selections
