from __future__ import annotations

import copy
import io
import logging
import numpy as np
import os
from contextlib import contextmanager
from collections.abc import Iterator
from typing import Any
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import MolsToGridImage
from rdkit import Chem

from .config import CUTOFF_STATES, UNIPKA_MODEL_FOLDER
from .state import AppState, ScanState

from ..py_interface import scan_pH, scan_pH_tautomers
from ..postprocess import draw_mols

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-pkasso")

MIN_MICROSTATE_PROBABILITY = 0.0001


class _WarningCollector(logging.Handler):
    def __init__(self, messages: list[str]) -> None:
        super().__init__(level=logging.WARNING)
        self.messages = messages

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@contextmanager
def capture_pkasso_warnings() -> Iterator[list[str]]:
    """Collect warnings emitted by the core workflow while preserving normal logging."""

    messages: list[str] = []
    handler = _WarningCollector(messages)
    core_logger = logging.getLogger("pkasso")
    core_logger.addHandler(handler)
    try:
        yield messages
    finally:
        core_logger.removeHandler(handler)


def _unique(messages: list[str]) -> list[str]:
    return list(dict.fromkeys(messages))


def prediction_kwargs(state: AppState) -> dict[str, Any]:
    unipka_options: dict[str, object] = {
        "folds": (2,),
    }
    if UNIPKA_MODEL_FOLDER is not None:
        unipka_options["model_dir"] = UNIPKA_MODEL_FOLDER

    models = {
        "molgpka": {"molgpka": {}},
        "unipka": {"unipka": unipka_options},
        "mixed": {"molgpka": {}, "unipka": unipka_options},
    }
    kwargs: dict[str, Any] = {"model": models[state.model]}
    if state.model in {"unipka", "mixed"}:
        kwargs.update(total_max_sites=8, nthreads=0)
    return kwargs


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def render_svg_image(svg: str | bytes) -> str:
    if isinstance(svg, bytes):
        return svg.decode("utf-8")
    return svg


def figure_to_svg(fig: Any) -> str:
    plt = _pyplot()
    if fig is None:
        fig = plt.gcf()
    elif hasattr(fig, "figure") and not hasattr(fig, "savefig"):
        fig = fig.figure

    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    plt.close(fig)
    return buffer.getvalue()


def compute_scan(state: AppState) -> None:

    state.error = None
    state.warnings.clear()
    state.scans.clear()
    captured_warnings: list[str] = []
    try:
        with capture_pkasso_warnings() as captured_warnings:
            method = state.tautomer_model if state.tautomer_search else None
            kwargs = prediction_kwargs(state)
            kwargs.update(
                name=state.ligand,
                cutoff_export=0.0,
                cutoff_states=CUTOFF_STATES,
                tautomer_model=method,
                free_energy_cutoff_individual=100,
                pHs=np.arange(0, 14.05, 0.1, dtype=np.float64),
            )
            if method == "attentivefp" and state.max_retain_tautomers > 1:
                entries = scan_pH_tautomers(
                    state.smiles,
                    tautomer_cutoff=state.tautomer_cutoff,
                    max_retain_tautomers=state.max_retain_tautomers,
                    **kwargs,
                )
                # The Python API returns one-based ranks in descending score order.
                state.scans = [ScanState(entry.result, entry) for entry in entries]
            else:
                state.scans = [ScanState(scan_pH(state.smiles, **kwargs))]
    finally:
        state.warnings = _unique(captured_warnings)


def materialize_microstates(state: ScanState) -> None:
    """Generate and retain the selected single-pH output from the scan."""

    captured_warnings: list[str] = []
    try:
        with capture_pkasso_warnings() as captured_warnings:
            molecule = state.scan.molecule_at(state.ph)
    finally:
        state.warnings = _unique([*state.warnings, *captured_warnings])

    selected_microstates = [
        (smiles, mol)
        for smiles, mol, probability in zip(
            molecule.smiles,
            molecule.mols,
            molecule.freqs,
        )
        if probability >= MIN_MICROSTATE_PROBABILITY
    ][: state.nmols_export]
    state.smiles_out = [smiles for smiles, _ in selected_microstates]
    # Narrow the highlights on copies so changing the limit leaves the cached pH result intact.
    state.mols_out = [Chem.Mol(mol) for _, mol in selected_microstates]
    states = [mol.GetProp("state_str") for mol in state.mols_out]
    for mol in state.mols_out:
        for atom in mol.GetAtoms():
            if atom.HasProp("_TitrationSite"):
                pos = atom.GetIntProp("_TitrationSite")
                if all(s[pos] == "1" for s in states):
                    atom.ClearProp("_TitrationSite")


def draw_molecule_grid(mols: list[Any], show_probability: bool = True) -> str:

    if not mols:
        return ""

    svg = draw_mols(
        mols,
        subImgSize=(400, 350),
        max_cols=3,
        show_probability=show_probability,
    )
    return render_svg_image(svg)


def draw_input_molecule(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    svg = MolsToGridImage([mol], molsPerRow=1, subImgSize=(460, 220), useSVG=True)
    return render_svg_image(svg)


def draw_single_molecule(mol: Any) -> str:

    svg = draw_mols([mol], subImgSize=(520, 430), max_cols=1, show_probability=False)
    return render_svg_image(svg)


def scan_figure_svg(state: ScanState, highlight_idx: int) -> str:

    max_idx = len(getattr(state.scan, "mols_relevant", []))
    highlight_idx = max(0, min(max_idx, highlight_idx))
    if highlight_idx not in state.scan_figures:
        fig = state.scan.plot_scan(highlight_idx=highlight_idx)
        state.scan_figures[highlight_idx] = figure_to_svg(fig)
    return state.scan_figures[highlight_idx]


def sdf_for_state(state: ScanState) -> bytes:

    sdf = ""
    for mol in state.mols_out:
        mol2 = copy.deepcopy(mol)
        mol2 = Chem.AddHs(mol2, addCoords=True)
        AllChem.EmbedMolecule(mol2, randomSeed=1, useRandomCoords=True)
        AllChem.UFFOptimizeMolecule(mol2)
        sdf += Chem.MolToMolBlock(mol2) + "\n$$$$\n"
    return sdf.encode("utf-8")
