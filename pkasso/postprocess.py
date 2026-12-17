"""Postprocessing utilities for pKasso outputs."""

from __future__ import annotations

import copy
import logging
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable
import warnings

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure as Figure_plt
from rdkit import Chem
from rdkit.Chem import AllChem, Mol
from rdkit.Chem.Draw import MolsToGridImage, MolDrawOptions
from .utils import is_jupyter, output_mol, titration_sites

if TYPE_CHECKING:
    from .main import MicrostateDistribution

warnings.filterwarnings(
    "ignore",
    category=SyntaxWarning,
    module=r"svgutils(\.|$)",
)
from svgutils.compose import SVG, Figure # noqa: E402


logger = logging.getLogger(__name__)


def draw_mols(
    mols: list[Mol] | tuple[Mol, ...],
    subImgSize: tuple[int, int] = (250, 200),
    max_cols: int = 4,
    show_probability: bool = True,
    fontsize: int = -1,
    highlight_titration_sites: bool = True,
) -> Any:
    """Draw a microstate grid, highlighting the retained titration sites by default."""
    opts = MolDrawOptions()
    opts.backgroundColour = (1, 1, 1, 1)
    opts.fixedFontSize = fontsize
    highlights = None
    if highlight_titration_sites:
        opts.setHighlightColour((1.0, 0.87, 0.55))
        opts.atomHighlightsAreCircles = True
        opts.highlightRadius = 0.4
        opts.standardColoursForHighlightedAtoms = True
        highlights = [
            [atom.GetIdx() for atom in mol.GetAtoms() if atom.HasProp("_TitrationSite")]
            for mol in mols
        ]

    if show_probability:
        legends = [f"{x.GetProp('_Name')}\n{float(x.GetProp('Probability')) * 100:.2f}" + r"%" for x in mols]
    else:
        legends = [f"{x.GetProp('_Name')}" for x in mols]

    img = MolsToGridImage(
        mols,
        molsPerRow=min(max_cols, len(mols)),
        subImgSize=subImgSize,
        legends=legends,
        highlightAtomLists=highlights,
        highlightBondLists=[[] for _ in mols],
        returnPNG=False,
        useSVG=True,
        drawOptions=opts,
    )
    return img


def save_sdf(mols: tuple[Mol], file: Path) -> None:
    """Save embedded and optimized mols to sdf"""
    with Chem.SDWriter(file) as f:
        for mol in mols:
            mol_3d = copy.deepcopy(mol)
            mol_h = Chem.AddHs(mol_3d)
            cid = AllChem.EmbedMolecule(mol_h, randomSeed=1, useRandomCoords=True)
            if cid != 0:
                raise ValueError(f"{mol.GetProp('_Name')} could not be embedded.")
            AllChem.UFFOptimizeMolecule(mol_h)
            f.write(mol_h)


@dataclass
class Microstate:
    """Single microstate class for output."""

    name: str
    name_state: str
    mol: Mol
    smiles: str
    freq: float
    q: int
    freq_sigma: float | None = None


@dataclass(frozen=True)
class Molecule:
    name: str
    microstates: tuple[Microstate, ...]

    smiles: tuple[str, ...] = field(init=False)
    mols: tuple[Mol, ...] = field(init=False)
    freqs: tuple[float, ...] = field(init=False)
    freqs_sigmas: tuple[float | None, ...] = field(init=False)
    qs: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "smiles", tuple(m.smiles for m in self.microstates))
        object.__setattr__(self, "mols", tuple(m.mol for m in self.microstates))
        object.__setattr__(self, "freqs", tuple(m.freq for m in self.microstates))
        object.__setattr__(self, "freqs_sigmas", tuple(m.freq_sigma for m in self.microstates))
        object.__setattr__(self, "qs", tuple(m.q for m in self.microstates))

def combine_results(
    name: str,
    state_strs: list[str],
    state_freqs: list[float],
    mols_lib: dict[str, Mol],
    state_qs: dict[str, int],
    state_freqs_sigmas: list[float | None] | None = None,
    *,
    indices: Sequence[int] = (),
) -> Molecule:
    """Clean up smiles and mols for output."""

    sites = titration_sites(indices, state_strs)
    microstates: list[Microstate] = []
    if state_freqs_sigmas is None:
        state_freqs_sigmas = [None for _ in state_freqs]

    for e_idx, (state_str, sfreq, sfreq_sigma) in enumerate(zip(state_strs, state_freqs, state_freqs_sigmas)):
        name_state = f"{name}_{e_idx}"
        mol = output_mol(mols_lib[state_str], sites)
        mol.SetProp("_Name", name_state)
        mol.SetProp("Probability", f"{sfreq}")
        if sfreq_sigma is not None:
            mol.SetProp("Probability_sigma", f"{sfreq_sigma}")
        mol.SetProp("state_str", state_str)
        _ = AllChem.Compute2DCoords(mol)
        smiles = Chem.MolToSmiles(mol)
        mol.SetProp("SMILES", smiles)
        sfreq_out = sfreq / np.sum(state_freqs)
        sfreq_sigma_out = None if sfreq_sigma is None else sfreq_sigma / np.sum(state_freqs)
        q = state_qs[state_str]
        mol.SetProp("net_charge", f"{q:.5f}")

        res = Microstate(
            name,
            name_state,
            mol,
            smiles,
            float(sfreq_out),
            q,
            None if sfreq_sigma_out is None else float(sfreq_sigma_out),
        )
        microstates.append(res)

    molecule = Molecule(name, tuple(microstates))
    return molecule


@dataclass
class Scan:
    """
    Store the output of a pH scan.
    Includes postprocessing methods for plotting.
    """

    name: str
    indices: list[int]
    state_strs_relevant: list[str]
    mols_relevant: list[Mol]
    sfreqs_relevant: list[NDArray[np.float64]]
    sfreqs_relevant_sigmas: list[NDArray[np.float64]]
    pHs: NDArray[np.float64]
    net_charges: NDArray[np.float64]
    net_charge_sigmas: NDArray[np.float64]
    sfreqs_not_relevant: list[NDArray[np.float64]]
    sfreqs_not_relevant_sigmas: list[NDArray[np.float64]]
    pkas_macro: dict[int, float]
    pkas_macro_sigmas: dict[int, float] = field(default_factory=dict)
    molecules: dict[float, Molecule] = field(default_factory=dict)
    microstate_distributions: dict[float, MicrostateDistribution] = field(default_factory=dict)
    input_smiles: str = ""
    _molecule_factory: Callable[[MicrostateDistribution], Molecule] | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        self.state_strs_conv = [mol.GetProp("_Name") for mol in self.mols_relevant]

    def molecule_at(self, pH: float, tolerance: float = 1e-8) -> Molecule:
        """Materialize and cache molecule output for a scanned pH value."""

        if tolerance < 0:
            raise ValueError("tolerance must be non-negative.")

        requested_pH = float(pH)
        available_pHs = self.molecules.keys() | self.microstate_distributions.keys()
        if available_pHs:
            nearest_pH = min(available_pHs, key=lambda candidate: abs(candidate - requested_pH))
            if abs(nearest_pH - requested_pH) <= tolerance:
                if nearest_pH not in self.molecules:
                    if self._molecule_factory is None:
                        raise RuntimeError("Scan has no molecule materializer.")
                    distribution = self.microstate_distributions[nearest_pH]
                    self.molecules[nearest_pH] = self._molecule_factory(distribution)
                return self.molecules[nearest_pH]

        raise KeyError(
            f"No scanned pH found at {requested_pH} within tolerance {tolerance}."
        )

    def export_macro_pkas(self, file: Path) -> None:
        """Write macro pKas from pooled microstates."""
        with open(file, "w") as f:
            f.write("idx,q0,q1,pka,pka_sigma\n")
            for idx, (q, pka) in enumerate(self.pkas_macro.items()):
                pka_sigma = self.pkas_macro_sigmas.get(q, np.nan)
                f.write(f"pKa{idx + 1},{q},{q + 1},{pka:.5f},{pka_sigma:.5f}\n")

    def print_macro_pkas(self) -> None:
        """Print macro pKa values."""
        print("Macro-pKa values:")
        for idx, (q, pka) in enumerate(self.pkas_macro.items()):
            pka_sigma = self.pkas_macro_sigmas.get(q)
            if pka_sigma is None:
                print(f"pKa{idx + 1} | {q + 1} --> {q} | {pka:.3f}")
            else:
                print(f"pKa{idx + 1} | {q + 1} --> {q} | {pka:.3f} +/- {pka_sigma:.3f}")

    def plot_mols(
            self,
            size_x: int = 200,
            size_y: int = 175,
            molsPerRow: int = 4,
            fontsize: int = -1
    ) -> Any:
        """Plot rdkit molecules for relevant states together with state strings.

        Returns IPython.core.display.SVG when called from notebook
        or str when called from script

        """

        for mol in self.mols_relevant:
            _ = AllChem.Compute2DCoords(mol)
            for atom in mol.GetAtoms():
                atom.SetAtomMapNum(0)

        return draw_mols(
            self.mols_relevant,
            subImgSize=(size_x, size_y),
            max_cols=molsPerRow,
            show_probability=False,
            fontsize=fontsize,
        )

    def plot_scan(
        self,
        highlight_idx: int = 0,
        show_legend: bool = True,
        fontsize: int = 12,
        legend_fontsize: int | None = None,
        yticks_net_charge: NDArray[np.float64] | None = None,
    ) -> Figure_plt:
        """Plot microstate frequencies and expert-model spread across pH.

        ``fontsize`` controls all plot text except the microstate legend. The
        legend defaults to four points smaller and can be set independently with
        ``legend_fontsize``.
        """

        # print(highlight_idx)

        if len(self.pHs) == 1:
            style = "o"
        else:
            style = "-"

        cmap = plt.colormaps["Spectral_r"]

        px = 1 / plt.rcParams["figure.dpi"]

        fig_scan, ax = plt.subplots(2, 1, figsize=(820 * px, 600 * px), height_ratios=[0.6, 0.4])

        for idx, (sfreq, sfreq_sigma) in enumerate(zip(self.sfreqs_not_relevant, self.sfreqs_not_relevant_sigmas)):
            ax[0].plot(self.pHs, sfreq * 100, style, color="gray", lw=1.0, alpha=0.3)

        for idx, (state_str, sfreq, sfreq_sigma) in enumerate(
            zip(self.state_strs_conv, self.sfreqs_relevant, self.sfreqs_relevant_sigmas)
        ):
            if len(self.state_strs_conv) > 1:
                if len(self.state_strs_conv) == 3 and idx == 1:
                    color = cmap((idx - 0.3) / (len(self.state_strs_conv) - 1))  # avoid invisible yellow
                else:
                    color = cmap(idx / (len(self.state_strs_conv) - 1))
            else:
                color = cmap(0)

            alpha = 1.0
            lw = 1.5
            if highlight_idx > 0:
                if highlight_idx - 1 == idx:
                    lw = 2.0
                else:
                    color = to_rgba("gray")
                    alpha = 0.3
                    lw = 1.0
            if np.any(sfreq_sigma > 0):
                ax[0].fill_between(
                    self.pHs,
                    np.clip((sfreq - sfreq_sigma) * 100, 0.0, 100.0),
                    np.clip((sfreq + sfreq_sigma) * 100, 0.0, 100.0),
                    color=color,
                    alpha=0.2 * alpha,
                    linewidth=0,
                )
            ax[0].plot(self.pHs, sfreq * 100, style, label=state_str, color=color, alpha=alpha, lw=lw)
        if show_legend:
            resolved_legend_fontsize = fontsize - 4 if legend_fontsize is None else legend_fontsize
            if len(self.state_strs_conv) > 8:
                ax[0].legend(
                    title="Microstate",
                    ncol=2,
                    fontsize=resolved_legend_fontsize,
                    title_fontsize=resolved_legend_fontsize,
                )
            elif len(self.state_strs_conv) > 1:
                ax[0].legend(
                    title="Microstate",
                    ncol=1,
                    fontsize=resolved_legend_fontsize,
                    title_fontsize=resolved_legend_fontsize,
                )

        ax[0].set_xlabel("pH", fontsize=fontsize)
        ax[0].set_ylabel("Probability [%]", fontsize=fontsize)
        ax[0].grid(alpha=0.3)

        if np.any(self.net_charge_sigmas > 0):
            ax[1].fill_between(
                self.pHs,
                self.net_charges - self.net_charge_sigmas,
                self.net_charges + self.net_charge_sigmas,
                color="black",
                alpha=0.12,
                linewidth=0,
            )
        ax[1].plot(self.pHs, self.net_charges, style, color="black")

        for idx, (q, pka) in enumerate(self.pkas_macro.items()):
            if (pka < self.pHs[0]) or (pka > self.pHs[-1]):
                continue
            x = np.argmin(np.abs(self.pHs - pka))
            if q + 1 > 0:
                color_rb = "tab:blue"
            else:
                color_rb = "tab:red"
            ax[1].plot(self.pHs[x], self.net_charges[x], "o", color=color_rb, markersize=5)
            pka_sigma = self.pkas_macro_sigmas.get(q)
            pka_label = f"{pka:.2f}" if pka_sigma is None else f"{pka:.2f}+/-{pka_sigma:.2f}"
            ax[1].text(self.pHs[x] + 0.1, self.net_charges[x] + 0.05, pka_label, fontsize=fontsize)

        ax[1].set_xlabel("pH", fontsize=fontsize)
        ax[1].set_ylabel("Net charge", fontsize=fontsize)

        ax[1].grid(alpha=0.3)

        if yticks_net_charge is not None:
            ax[1].set_yticks(yticks_net_charge)

        if len(self.pHs) > 1:
            for idx in range(2):
                ax[idx].set(xlim=(self.pHs[0], self.pHs[-1]))
                ax[idx].set_xticks(np.arange(self.pHs[0], self.pHs[-1] + 0.001, 1))

        for axis in ax:
            axis.tick_params(axis="both", which="major", labelsize=fontsize)

        ax[0].set_title(self.name, fontsize=fontsize)

        fig_scan.tight_layout()
        plt.close(fig_scan)
        return fig_scan

    def export_scan(self, file: Path, fig_scan: Figure_plt, fig_mols: Any, size_y: float = 150.0) -> None:
        """Combine pH scan and molecule drawings and save to file."""

        N_relevant_states = len(self.state_strs_relevant)

        with tempfile.NamedTemporaryFile(suffix=".svg", mode="w", delete=True) as f:
            fig_scan.savefig(f.name, transparent=True)
            f.flush()
            svg_scan = SVG(f.name)

        img_data: str = ""
        if is_jupyter():
            img_data = fig_mols.data
        else:
            img_data = fig_mols

        with tempfile.NamedTemporaryFile(suffix=".svg", mode="w", delete=True) as f:
            f.write(img_data)
            f.flush()
            svg_mols = SVG(f.name)

        self.compose_image(svg_scan, svg_mols, file, N_relevant_states, size_y=size_y)

    @staticmethod
    def compose_image(svg_scan: SVG, svg_mols: SVG, file: Path, N_relevant_states: int, size_y: float = 150.0) -> None:
        """Combine SVG objects of pH scan and rdkit molecule drawings."""

        if N_relevant_states % 4 == 0:
            y = 420 + (N_relevant_states // 4) * size_y
        else:
            y = 420 + (N_relevant_states // 4 + 1) * size_y

        Figure(
            "600px",
            f"{y}px",
            svg_scan.move(0, 0),
            svg_mols.move(0, 420),
        ).save(str(file))

    def save_sdf(self, file: Path) -> None:
        """
        Write sdf file with all relevant mols, optimized geometry with rdkit.
        Includes explicit hydrogens.
        """

        with Chem.SDWriter(file) as f:
            for mol in self.mols_relevant:
                mol_3d = copy.deepcopy(mol)
                mol_h = Chem.AddHs(mol_3d)
                cid = AllChem.EmbedMolecule(mol_h, randomSeed=1, useRandomCoords=True)
                if cid != 0:
                    raise ValueError(f"{mol.GetProp('_Name')} could not be embedded.")
                AllChem.UFFOptimizeMolecule(mol_h)
                f.write(mol_h)
