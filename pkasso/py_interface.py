"""High-level Python interface for running pKasso predictions."""

import math
from collections.abc import Callable, Iterator
from copy import copy
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import numpy as np
from numpy.typing import NDArray
from tqdm import tqdm
from rdkit.Chem import MolToSmiles
from rdkit.Chem.rdchem import Mol

from .main import TAUTOMER_SEARCH_ERROR, pKasso
from .predict_pka import ModelInput
from .postprocess import Scan


T = TypeVar("T")
Protonation = tuple[tuple[str, ...], tuple[Mol, ...]]


@dataclass
class TautomerResult(Generic[T]):
    """One independently calculated result and its input tautomer, ranked from one."""

    tautomer_smiles: str
    score: float | None
    rank: int
    result: T
    tautomer_model: str
    fallback: bool = False


def _smiles(inp: str | Mol) -> str:
    return MolToSmiles(inp) if isinstance(inp, Mol) else inp


def _resolve_model_kwargs(
    kwargs: dict[str, Any],
    model: ModelInput | None,
) -> dict[str, Any]:
    """Pass the public model mapping to pKasso."""

    pkasso_kwargs = dict(kwargs)
    if "pka_predictor_cls" in pkasso_kwargs or "pka_predictor_classes" in pkasso_kwargs:
        raise ValueError("Python entry points accept a model mapping, not predictor classes.")
    if model is not None:
        pkasso_kwargs["model"] = model
    return pkasso_kwargs


def _validate_prediction_options(pH: float | None, kwargs: dict[str, Any]) -> None:
    """Validate numeric options exposed by the Python entry points."""

    if "tautomer_search" in kwargs:
        raise TypeError(TAUTOMER_SEARCH_ERROR)
    if "max_tautomers" in kwargs:
        raise TypeError("max_tautomers was renamed to max_enumerate_tautomers.")
    for option in ("tautomer_mode", "tautomer_cutoff", "max_retain_tautomers"):
        if option in kwargs:
            raise TypeError(f"Unexpected {option}. Use protonate_tautomers or scan_pH_tautomers for multiple tautomers.")
    if pH is not None and not math.isfinite(pH):
        raise ValueError("pH must be finite.")

    cutoff_export = kwargs.get("cutoff_export")
    if cutoff_export is not None and (not math.isfinite(cutoff_export) or cutoff_export < 0 or cutoff_export > 1):
        raise ValueError("cutoff_export must be between 0 and 1.")


def protonate(
    inp: str | Mol,
    pH: float = 7.0,
    model: ModelInput | None = None,
    nthreads: int = 0,
    *,
    tautomer_model: str | None = "rdkit",
    max_enumerate_tautomers: int = 20,
    **kwargs: Any,
) -> Protonation:
    """
    Helper function to run pkasso via:

    ```
    from pkasso import protonate

    name = 'mymolecule'
    smiles = r'OC(=O)C(c1ccc(O)cc1)CNCCN'
    pH = 7.0
    cutoff_export = 0.2

    smiles, mols = protonate(smiles, name=name, pH=pH, cutoff_export=cutoff_export)
    ```

    Select and configure predictors with an ordered mapping, for example
    ``model={"molgpka": {}, "unipka": {"gpu": True}}``.
    ``nthreads`` controls RDKit, MolGpKa, and Uni-pKa CPU thread counts.
    """

    _validate_prediction_options(pH, kwargs)

    ap = pKasso(
        _smiles(inp),
        nthreads=nthreads,
        tautomer_model=tautomer_model,
        max_enumerate_tautomers=max_enumerate_tautomers,
        **_resolve_model_kwargs(kwargs, model),
    )
    return _protonate(ap, pH)


def _protonate(ap: pKasso, pH: float) -> Protonation:
    molecule = ap.run_single(pH=pH)
    return molecule.smiles, molecule.mols


def _batch_runs(inputs: list[str | Mol], tautomer_model: str | None, **kwargs: Any) -> Iterator[pKasso]:
    if tautomer_model != "attentivefp":
        for inp in inputs:
            yield pKasso(_smiles(inp), tautomer_model=tautomer_model, **kwargs)
        return

    # Bound the number of candidate graphs in memory across a large library.
    for start in range(0, len(inputs), 32):
        chunk = [_smiles(inp) for inp in inputs[start : start + 32]]
        template = pKasso(chunk[0], tautomer_model=tautomer_model, **kwargs)
        for smiles, (selected,) in zip(chunk, template._select_tautomers(chunk), strict=True):
            run = copy(template)
            run.smiles = smiles
            run._selected_tautomer = selected
            yield run


def batch_protonate(
    input_list: list[str | Mol],
    pH: float = 7.0,
    model: ModelInput | None = None,
    nthreads: int = 0,
    progress: bool = True,
    *,
    tautomer_model: str | None = "rdkit",
    max_enumerate_tautomers: int = 20,
    **kwargs: Any,
) -> tuple[list[tuple[str, ...]], list[tuple[Mol, ...]]]:
    """
    Batch process a list of smiles or a list of rdkit Mol objects.

    Use:
    ```
    from pkasso import batch_protonate

    batch_input = [
        'C1CNCCN(C1)S(=O)(=O)C2=CC=CC3=C2C=CN=C3',
        'OC(=O)C(c1ccc(O)cc1)CNCCN',
        'C1=C(NC=N1)CCN',
    ]

    smiles_out, mols_out = batch_protonate(batch_input, pH=7., cutoff_export=0.2)
    ```

    Set ``progress=False`` to disable the progress bar.
    """

    _validate_prediction_options(pH, kwargs)

    batch_smiles: list[tuple[str, ...]] = []
    batch_mols: list[tuple[Mol, ...]] = []

    runs = _batch_runs(
        input_list,
        tautomer_model,
        nthreads=nthreads,
        max_enumerate_tautomers=max_enumerate_tautomers,
        **_resolve_model_kwargs(kwargs, model),
    )
    for run in tqdm(runs, total=len(input_list), disable=not progress):
        smiles, mols = _protonate(run, pH)
        batch_smiles.append(smiles)
        batch_mols.append(mols)

    return batch_smiles, batch_mols


def scan_pH(
    inp: str | Mol,
    pHs: NDArray[np.float64] | list[float] = np.arange(0, 14.1, 0.25, dtype=np.float64),
    model: ModelInput | None = None,
    nthreads: int = 0,
    *,
    tautomer_model: str | None = "rdkit",
    max_enumerate_tautomers: int = 20,
    **kwargs: Any,
) -> Scan:
    """
    Run pkasso pH scan

    ```
    from pkasso import scan_pH

    smiles = r'OC(=O)C(c1ccc(O)cc1)CNCCN'
    name = 'mymolecule'

    scan = scan_pH(
        smiles,
        name = name,
    )

    scan.print_macro_pkas()
    scan.plot_scan()
    scan.plot_mols()
    ```
    """

    _validate_prediction_options(None, kwargs)

    pHs_arr = _validate_pHs(pHs)
    ap = pKasso(
        _smiles(inp),
        nthreads=nthreads,
        tautomer_model=tautomer_model,
        max_enumerate_tautomers=max_enumerate_tautomers,
        **_resolve_model_kwargs(kwargs, model),
    )
    return ap.run_scan(pHs=pHs_arr)


def _validate_pHs(pHs: NDArray[np.float64] | list[float]) -> NDArray[np.float64]:
    pHs_arr: NDArray[np.float64] = np.asarray(pHs, dtype=np.float64)
    if pHs_arr.ndim != 1:
        raise ValueError("pHs must be one-dimensional.")
    if pHs_arr.size == 0:
        raise ValueError("pHs must not be empty.")
    if not np.all(np.isfinite(pHs_arr)):
        raise ValueError("pHs must contain only finite values.")

    return pHs_arr


def _tautomer_results(
    inp: str | Mol,
    calculate: Callable[[pKasso], T],
    tautomer_model: str,
    tautomer_cutoff: float | None,
    max_retain_tautomers: int,
    **kwargs: Any,
) -> list[TautomerResult[T]]:
    if tautomer_model != "attentivefp":
        raise ValueError("Multiple-tautomer calculations require tautomer_model='attentivefp'.")
    cutoff = 0.0 if tautomer_cutoff is None else tautomer_cutoff
    if not 0 <= cutoff <= 1:
        raise ValueError("tautomer_cutoff must be finite and between 0 and 1, or None.")

    template = pKasso(_smiles(inp), tautomer_model=tautomer_model, **kwargs)
    selected = template._select_tautomers(
        [template.smiles],
        cutoff=cutoff,
        max_retain_tautomers=max_retain_tautomers,
    )[0]
    results = []
    for rank, candidate in enumerate(selected, start=1):
        # Copy only the configuration before _setup creates any mutable microstate
        # caches. Each lazy Scan retains its own run through its molecule factory.
        run = copy(template)
        run._selected_tautomer = candidate
        result = calculate(run)
        results.append(TautomerResult(candidate.smiles, candidate.score, rank, result, candidate.model, candidate.fallback))
    return results


def protonate_tautomers(
    inp: str | Mol,
    pH: float = 7.0,
    model: ModelInput | None = None,
    nthreads: int = 0,
    *,
    tautomer_model: str = "attentivefp",
    tautomer_cutoff: float | None = 0.43,
    max_enumerate_tautomers: int = 20,
    max_retain_tautomers: int = 5,
    **kwargs: Any,
) -> list[TautomerResult[Protonation]]:
    """Protonate ranked tautomers independently. None or zero disables the stability filter."""
    _validate_prediction_options(pH, kwargs)
    return _tautomer_results(
        inp,
        lambda run: _protonate(run, pH),
        tautomer_model,
        tautomer_cutoff,
        max_retain_tautomers,
        nthreads=nthreads,
        max_enumerate_tautomers=max_enumerate_tautomers,
        **_resolve_model_kwargs(kwargs, model),
    )


def scan_pH_tautomers(
    inp: str | Mol,
    pHs: NDArray[np.float64] | list[float] = np.arange(0, 14.1, 0.25, dtype=np.float64),
    model: ModelInput | None = None,
    nthreads: int = 0,
    *,
    tautomer_model: str = "attentivefp",
    tautomer_cutoff: float | None = 0.43,
    max_enumerate_tautomers: int = 20,
    max_retain_tautomers: int = 5,
    **kwargs: Any,
) -> list[TautomerResult[Scan]]:
    """Scan pH independently for each retained tautomer, in descending score order."""
    _validate_prediction_options(None, kwargs)
    grid = _validate_pHs(pHs)
    return _tautomer_results(
        inp,
        lambda run: run.run_scan(pHs=grid),
        tautomer_model,
        tautomer_cutoff,
        max_retain_tautomers,
        nthreads=nthreads,
        max_enumerate_tautomers=max_enumerate_tautomers,
        **_resolve_model_kwargs(kwargs, model),
    )
