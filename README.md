# pKasso

Developed by [Bind Research](https://bindresearch.org/).

When using pKasso for your work, please cite our preprint:

```
Sören von Bülow, Candide Champion, Gogulan Karunanithy, Gabriella T. Heller, Thomas Löhr.
pKasso: Accurate and accessible prediction of small-molecule protonation states. ChemRxiv (2026).
DOI: https://doi.org/10.26434/chemrxiv.15011954/v1
```
# Protonation state prediction for small molecules

pKasso determines protonation states for small molecules from SMILES strings or RDKit molecule objects. pKasso is open-source and free to use (MIT Licence).

Protonation microstates describe the unique charge patterns on protonable sites of molecules. The acid/base equilibria (micro-pKa values) of individual protonable sites are coupled, leading to a graph of free energy difference between protonation microstates. pKasso computes this graph based on micro-pKa predictions from [MolGpKa](https://github.com/Xundrug/MolGpKa) (MIT) and optionally standard state free energies from [Uni-pKa](https://github.com/dptech-corp/Uni-pKa) (Apache-2.0). pKasso then converts the results into pH-dependent absolute microstate probabilities and predicts net acid/base equilibria (macro-pKa values) of the molecule.

*pKasso is under active development. Features, prediction models, and results may change in future releases.*

## Try it quickly with `uvx`
```sh
uvx pkasso --smiles 'CCCCNCCCN'
```

## Local installation

### Basic install (MolGpKa)
```
# Create conda environment
conda create -n pkasso python=3.12
conda activate pkasso

# Install pkasso from PyPI
pip install pkasso
```

### Mixed mode (MolGpKa + Uni-pKa)

pKasso can be run with a mixed model based on MolGpKa and Uni-pKa. In that case, install `pKasso[unipka]`.

The Uni-pKa models distributed with unipkainfer used for `pKasso[unipka]` were trained using data from:

```
Jonathan Zheng, & Lafontant-Joseph, O. (2026).
IUPAC/Dissociation-Constants: v2.3d (Versions v2-3d) [Dataset].
Zenodo. https://doi.org/10.5281/zenodo.19112621 (CC BY-NC 4.0 Licence).
```

Commercial use of the model weights is not authorised without additional permission from the relevant rights holders. This includes the use of the pKasso(Uni-pKa) and pKasso(mixed) models.

```
# Create conda environment
conda create -n pkasso python=3.12
conda activate pkasso

# Install pkasso with Uni-pKa support from PyPI
pip install pkasso[unipka]
```

Mixed mode is more computationally demanding and profits from a GPU. It can run in CPU-only mode as well, albeit more slowly.

### Local webserver

For the local webserver with all prediction options, run these commands from the pKasso
source directory with the `tautomerinfer` checkout alongside it.

```bash
python -m pip install -e ../tautomerinfer -e '.[webserver,unipka,tautomer]'
pkasso-web
```

For MolGpKa with RDKit alone, install `pip install 'pkasso[webserver]'`.
The [Docker image](https://github.com/bindresearch/pkasso/pkgs/container/pkasso)
includes Uni-pKa. AttentiveFP requires `tautomerinfer` in the server environment.

Turn **Tautomer search** off to scan the standardized input. With search on,
choose **RDKit** (default) or **AttentiveFP**. Set **Max tautomers** to 1 for the
best AttentiveFP candidate, or use a higher limit to compare independent scans
at or above the **Stability cutoff**. Each scan shows the processed input structure
and its SMILES. When comparing tautomers, the highest-scoring result opens first.
Click anywhere on a tautomer header to show or hide its scan.

## Run pKasso

The easiest way to run pKasso is via the [webserver](https://tools.bindresearch.org/pkasso) hosted by Bind Research.


### Command line interface

The command line interface is called via `pkasso`. 

1) `pkasso single`: Calculate single pH-dependent microstate probabilities given a SMILES string
2) `pkasso batch`: Batch process a .smi file to calculate pH-dependent microstates
3) `pkasso scan`: Scan a pH range and plot the microstate distributions for all pH values (for a single molecule); calculate macro-pKa values.

```
pkasso --smiles 'CCCCNCCCN'
# equivalent to
# pkasso single --smiles 'CCCCNCCCN'
```

Get help for different pKasso options (single prediction, batch prediction, pH scan) with
```
pkasso --help
pkasso single --help
pkasso batch --help
pkasso scan --help
```

All commands accept `--model molgpka` (the default), `--model unipka`, or `--model mixed`. The mixed model combines MolGpKa with Uni-pKa. Uni-pKa and mixed mode also accept `--gpu` for GPU inference.

```bash
pkasso single --smiles "CC(=O)O" --model mixed
pkasso single --smiles "CC(=O)O" --model unipka --gpu
```

An additional argument `--unipka-model-folder` (defaults to `~/.local/share/unipkainfer/models`) can be provided to define where the Uni-pKa model checkpoint should be stored. A missing checkpoint is downloaded on first use.

### Tautomer selection

By default pKasso selects one tautomer using RDKit's chemical scores, filters and MMFF ranking.
To use the optional [Tautomer-Predictor](https://github.com/xiaolinpan/Tautomer-Predictor)
by [Pan et al.](https://doi.org/10.1039/D6SC03714C), install the two local packages
from the pKasso source directory while `tautomerinfer` is unpublished.

```bash
python -m pip install -e ../tautomerinfer -e '.[tautomer]'
pkasso single --smiles 'CC(=O)CC(C)=O' --tautomer-model attentivefp
pkasso scan --smiles 'CC(=O)CC(C)=O' --tautomer-model attentivefp --tautomer-mode stable
```

The first inference downloads a checksum-verified checkpoint from the pinned upstream repository.
To run offline, set `TAUTOMERINFER_CHECKPOINT` to a local copy of `checkpoints/best_model_state_dict.pt`.
CPU is the default. Use `tautomer_device="cuda"` in Python or `--gpu` in the CLI
(which also enables CUDA for Uni-pKa when selected).

```python
from pkasso import protonate, protonate_tautomers, scan_pH_tautomers

smiles = "CC(=O)CC(C)=O"
states, mols = protonate(smiles, tautomer_model=None)  # keep the standardized input
states, mols = protonate(smiles, tautomer_model="attentivefp")  # highest score

for entry in protonate_tautomers(smiles, pH=7.4):
    print(entry.rank, entry.tautomer_smiles, entry.score, entry.tautomer_model, entry.fallback)
    states, mols = entry.result

scans = scan_pH_tautomers(smiles, tautomer_cutoff=None, max_retain_tautomers=10)
scans[0].result.print_macro_pkas()
```

- `protonate`, `scan_pH` and `batch_protonate` keep their return types. Replace
  `tautomer_search=False` with `tautomer_model=None` (CLI `--tautomer-mode input`).
  For `tautomer_search=True`, omit the option or set `tautomer_model="rdkit"` (CLI `--tautomer-mode best`).
- `protonate_tautomers` and `scan_pH_tautomers` require AttentiveFP and always return a list
  of `TautomerResult` objects. Use `--tautomer-mode stable --tautomer-model attentivefp`
  with CLI `single` or `scan`. Multiple outputs receive rank suffixes such as `_t01` and `_t02`.
- `max_enumerate_tautomers` (formerly `max_tautomers`, CLI `--max-enumerate-tautomers`) defaults
  to 20 for both models. Incomplete enumeration preserves the standardized input with a warning.
  Residual atomic charges after neutralization force a single RDKit selection when AttentiveFP
  was requested. Both fallbacks have `score=None` and `fallback=True`.
- Multiple-tautomer calculations retain up to `max_retain_tautomers=5` (CLI `--max-retain-tautomers`)
  in descending score order. The inclusive `tautomer_cutoff` defaults to 0.43.
  If none qualify, the best candidate is flagged as a fallback. Use `None` or `0.0`
  (CLI `--tautomer-cutoff 0`) to disable score filtering. The retention limit still applies.
- Protonation probabilities, `cutoff_export` and macro-pKa values are calculated independently
  per tautomer. Stability scores only determine which inputs to process.

### Python interface

```
from pkasso import protonate

name = 'mymolecule'
smiles = r'CCCCNCCCN'
pH = 7.0

# Include microstates with probability of 20% compared to most probable microstate
# Select cutoff_export = 1. to only output the most likely microstate
cutoff_export = 0.2

# protonate accepts a smiles string or an rdkit Mol as input
smiles_out, mols_out = protonate(smiles, name=name, pH=pH, cutoff_export=cutoff_export)
print(smiles_out)
```

Predictors and their options are selected with a dictionary:

```python
model = {
    "molgpka": {},
    "unipka": {
        # "model_dir": "/path/to/unipka/models",
        "folds": (2,),
        "gpu": True,
    },
}
smiles_out, mols_out = protonate(smiles, model=model, pH=pH, nthreads=8)
```

(Ensure that molgpka is the first listed predictor in the dictionary.)

Five variants of Uni-pKa were trained (fold 0 to fold 4). The variants have similar accuracy. By default (including the CLI) fold 2 is used. The selected Uni-pKa model fold is downloaded from Hugging Face on first use and cached for later processes. All model checkpoints are cached in the user data directory. Uncomment the `"model_dir"` keyword to manually define the cache folder. We have extracted the basic Uni-pKa, Uni-Mol, and Uni-Core functions needed for pKasso(Uni-pKa) inference and split them off the main Uni-pKa and Uni-Core repositories to reduce installation size for pKasso(Uni-pKa). The resulting `unipkainfer` package, published on `PyPI`, is installed automatically if pKasso is installed with Uni-pKa support: `pip install pkasso[unipka]`.

`nthreads` controls RDKit preprocessing, MolGpKa PyTorch inference, and Uni-pKa preprocessing.

For more examples, see the [jupyter notebook](https://github.com/bindresearch/pkasso/blob/main/example/example.ipynb).

We use heuristic rules to exclude and modify certain prediction results from MolGpKa and Uni-pKa. The full list of exclusions and modifications is in Table S1 in the preprint (to be published) or [csv file](pkasso/data/pka_corrections.csv) for the full list.
