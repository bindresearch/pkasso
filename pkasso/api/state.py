from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .config import DEFAULT_LIGAND, DEFAULT_SMILES

if TYPE_CHECKING:
    from ..postprocess import Scan
    from ..py_interface import TautomerResult


@dataclass
class ScanState:
    """Controls, exports and plot cache belonging to one independent calculation."""

    scan: Scan
    tautomer: TautomerResult[Scan] | None = None
    ph: float = 7.0
    nmols_export: int = 3
    smiles_out: list[str] = field(default_factory=list)
    mols_out: list[Any] = field(default_factory=list)
    scan_figures: dict[int, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class AppState:
    ligand: str = DEFAULT_LIGAND
    smiles: str = DEFAULT_SMILES
    model: str = "molgpka"
    tautomer_search: bool = True
    tautomer_model: str = "rdkit"
    tautomer_cutoff: float = 0.43
    max_retain_tautomers: int = 5
    scans: list[ScanState] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


SESSIONS: dict[str, AppState] = {}


def update_state_from_form(state: AppState, form: dict[str, str]) -> None:
    state.ligand = form.get("ligand", DEFAULT_LIGAND).strip() or DEFAULT_LIGAND
    state.smiles = form.get("smiles", DEFAULT_SMILES).strip()
    state.tautomer_search = form.get("tautomer_search") == "on"
    model = form.get("model", "molgpka")
    state.model = model if model in {"molgpka", "unipka", "mixed"} else "molgpka"
    if not state.tautomer_search:
        return

    method = form.get("tautomer_model", "rdkit")
    if method not in {"rdkit", "attentivefp"}:
        raise ValueError("Choose RDKit or AttentiveFP for tautomer selection.")
    state.tautomer_model = method
    if method != "attentivefp":
        return

    try:
        limit = int(form.get("max_retain_tautomers", "5"))
        cutoff = float(form.get("tautomer_cutoff", "0.43")) if limit > 1 else state.tautomer_cutoff
    except ValueError as exc:
        raise ValueError("Enter a whole number of tautomers and a numeric stability cutoff.") from exc
    if not 1 <= limit <= 20:
        raise ValueError("Max tautomers must be a whole number from 1 to 20.")
    if not 0 <= cutoff <= 1:
        raise ValueError("Stability cutoff must be between 0 and 1.")
    state.max_retain_tautomers = limit
    state.tautomer_cutoff = cutoff


def update_microstate_selection(state: ScanState, ph: str, nmols_export: str) -> None:
    """Validate controls used to select lazy single-pH output."""

    try:
        state.ph = max(0.0, min(14.0, float(ph)))
    except ValueError:
        state.ph = 7.0

    try:
        state.nmols_export = max(1, min(20, int(nmols_export)))
    except ValueError:
        state.nmols_export = 3
