# Map2GeoModelGravMag

Map2GeoModelGravMag generates synthetic gravity and magnetic datasets from
geological polygons. It rasterizes surface geology, builds an optionally
deformed 3D lithology model, samples rock properties, and runs FFT-based
forward modeling. Outputs are designed for machine-learning workflows and
include the modeled arrays, spatial coordinates, masks, reproducibility data,
and a snapshot of the effective configuration.

## Features

- Rasterizes mapped geological units and projects them into a 3D categorical model.
- Applies optional reproducible 2D and 3D geological deformation.
- Samples density and magnetic susceptibility by generalized rock class.
- Runs gravity-only, magnetic-only, or combined Gauss-FFT forward models.
- Optionally compares modeled fields with observed TMI/RTP and Gz rasters.
- Reprojects observed rasters to the model CRS and preserves validity masks.
- Exports cropped 2D surfaces or full 3D property volumes to NumPy archives.
- Produces optional PDF diagnostics and PyVista/VTK outputs.

## Requirements

- Python 3.10 or 3.11
- The Python packages listed in `requirements.txt`
- A geology vector dataset readable by GeoPandas
- A spreadsheet mapping source geological unit codes to the supported
  `10_classes` lithofacies scheme

Input datasets are not included in this repository. `config.example.yaml` is
preconfigured for the example dataset below. Download the dataset and place its
files in the documented `data/` subdirectories. 

An example dataset is available from: Bellefleur, G., 2026.
*Map2GeoModelGravMag Reproducibility Dataset: Snow Lake Gravity–Magnetic
Modelling Example* [Data set]. Zenodo.
[https://doi.org/10.5281/zenodo.20723118](https://doi.org/10.5281/zenodo.20723118).

## Installation

Map2GeoModelGravMag is distributed as a source-only application. Clone or download the repository, and run the
commands below from its root directory.

From the repository root:

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Then install the runtime, testing, and documentation dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Configuration

Create a local configuration from the portable template:

```powershell
Copy-Item config.example.yaml config.local.yaml
```

On Linux/macOS, use `cp config.example.yaml config.local.yaml` instead. Local
configuration files matching `config.local.yaml` are ignored by Git.

At minimum, review these settings in the copied file:

| Setting | Purpose |
| --- | --- |
| `infile` | Geology vector file. |
| `crs` | Authoritative CRS for CLI bounds, geology, model coordinates, and outputs. |
| `path_output` | Destination for UUID-named `.npz`, `.log`, and optional plot files; the directory is created automatically. |
| `file_with_natmap_classes` | Spreadsheet mapping source geology codes to modeled classes. |
| `key_column` | Geological unit-code column in the lookup table. |
| `value_column` | Generalized lithofacies column. |
| `swap_rock_type_coding` | Required mapping of source-code overrides, such as `{P2: ulmaf}`; use `{}` for no overrides. |
| `mag_modeling_methods` | Magnetic methods to run; use `[]` for no magnetic model. |
| `gravi_modeling_methods` | Gravity methods to run; use `[]` for no gravity model. |
| `save_output_grid_mode` | `2d` for surface property slices or `3d` for full cropped property volumes. |

Invalid `swap_rock_type_coding` source codes or destination classes stop the
run with an explicit configuration-file error.

## Quick start

Run the main workflow with an area of interest (AOI), horizontal cell sizes,
and horizontal modeling padding:

```bash
python main.py --config config.local.yaml --minx 425500 --miny 6065500 --maxx 438300 --maxy 6078300 --dx 50 --dy 50 --hpadding 500
```

The CLI arguments are:

- `--config`, `-c`: YAML configuration file.
- `--minx`, `--miny`, `--maxx`, `--maxy`: unpadded area of interest (AOI) outer cell edges.
- `--dx`, `--dy`: horizontal cell sizes in metres; both must be supplied.
- `--hpadding`: modeling padding in metres, added on every horizontal side and
  removed from the exported AOI products.
- `--random_seed`: optional per-run override of the configured seed.
- `--grid_spacing`: deprecated isotropic alias for `--dx value --dy value`.

The area of interest spans must be exact multiples of their corresponding cell sizes.
Likewise, `hpadding` must represent an integer number of cells for both `dx`
and `dy`. Horizontal arrays use `(ny, nx)` order, row 0 is the southern edge,
and saved coordinate vectors contain cell centres.

## Modeling controls - Supported forward methods

Magnetic method IDs:

| ID | Method |
| ---: | --- |
| 1 | `magnetic_TMI_prism_GaussFFT` |
| 2 | `magnetic_TMI_prism_GP1975_GaussFFT` |
| 3 | `magnetic_Bx_prism_GaussFFT` |
| 4 | `magnetic_By_prism_GaussFFT` |
| 5 | `magnetic_Bz_prism_GaussFFT` |
| 6 | `magnetic_Bxx_prism_GaussFFT` |
| 7 | `magnetic_Bxy_prism_GaussFFT` |
| 8 | `magnetic_Bxz_prism_GaussFFT` |
| 9 | `magnetic_Byy_prism_GaussFFT` |
| 10 | `magnetic_Byz_prism_GaussFFT` |
| 11 | `magnetic_Bzz_prism_GaussFFT` |

Gravity method IDs:

| ID | Method |
| ---: | --- |
| 1 | `gravity_Gz_prism_GaussFFT` |
| 2 | `gravity_Gx_prism_GaussFFT` |
| 3 | `gravity_Gy_prism_GaussFFT` |
| 4 | `gravity_Gxx_prism_GaussFFT` |
| 5 | `gravity_Gxy_prism_GaussFFT` |
| 6 | `gravity_Gxz_prism_GaussFFT` |
| 7 | `gravity_Gyy_prism_GaussFFT` |
| 8 | `gravity_Gyz_prism_GaussFFT` |
| 9 | `gravity_Gzz_prism_GaussFFT` |

## Observed-field QC

Observed field rasters are optional and are used for QC comparison with the modelled gravity and magnetic responses. 
When geometric deformation is enabled, the corresponding deformation is also applied to the observed data so 
that it remains spatially registered with the modelled data:

- Enable magnetic data with `use_and_plot_field_mag: 1`. `path_input_mag` must
  contain observed TMI/RTP data, and `mag_component_to_plot` must be `1`.
- Enable gravity data with `use_and_plot_field_gravi: 1`. `path_input_gravi`
  must contain observed Gz data, and `gravi_component_to_plot` must be `1`.
- Modeled method 1 must be enabled for every observed modality.

Set `field_mag_crs` or `field_gravi_crs` when the configured CRS must override
missing or incorrect raster metadata. Otherwise, the embedded raster CRS is
used. 

A sample is valid only when it is finite, unmasked by the raster, and greater
than `default_mag_value` or `default_gravi_value`. Invalid cells are filled only
for deformation and Fourier processing, then restored to `NaN` in exported
observed-field products. 

## Outputs

Each run uses a UUID stem and writes a log plus a NumPy `.npz` archive under
`path_output`. Optional PDF and VTK products use the same stem.

Important archive entries include:

- `lf10_3D`, `density_3D`, and `susc_3D`: surface slices in `2d` mode or full
  earth-only volumes in `3d` mode. An unavailable physical property is stored
  as `NaN` values.
- `gravfields` and `magfields`: modeled components ordered according to the
  corresponding configured method lists.
- `simgrav_tilt`, `simmag_tilt`, and optional observed-field derivatives and
  tilt arrays.
- `fieldmag`, `fieldgravi`, `fieldmag_valid_mask`, and
  `fieldgravi_valid_mask` for observed-field workflows.
- `modeled_method_name_map` and `has_*` availability flags for interpreting
  optional products safely.
- `model_crs` and observed-raster CRS provenance fields.
- `x_coords*`, `y_coords*`, `z_coords*`, AOI/crop bounds, cell sizes, padding,
  and grid-registration metadata.
- `params`, `replay_2D`, `seed_3D`, `npz_schema_version`, and
  `npz_requires_allow_pickle`.

The archive retains Python-object values for compatibility with downstream
projects. Load only trusted workflow outputs with `allow_pickle=True`:

```python
import pickle

import numpy as np

with np.load("output.npz", allow_pickle=True) as archive:
    params = archive["params"].item()
    replay_2d = pickle.loads(archive["replay_2D"].item())
    method_names = archive["modeled_method_name_map"].item()
    schema_version = int(archive["npz_schema_version"])
```

## Documentation

Sphinx AutoAPI generates the API reference from the source docstrings. Build
the documentation from the repository root with the same strict command used
by CI:

```bash
python -m sphinx -M html Docs Docs/_build -W --keep-going
```

Open `Docs/_build/html/index.html` after the build. Windows users may also run
`.\make.bat html` from the `Docs` directory.

## Testing

Run the complete regression suite from the repository root:

```bash
python -m pytest
```

GitHub Actions runs the tests and strict documentation build on every push and
pull request.

## UBC Grid Utilities

Utilities in `UBC_util/` provide high-level support for working with UBC-style
grid models. In particular, they enable loading and preparing density and
magnetic susceptibility models in UBC grid format so these properties can be
used directly in the modeling workflow.

The folder includes scripts for model I/O, grid-based setup, and basic model
conditioning, along with a dedicated `UBC_config.yaml` for UBC-specific
settings. Run forward modeling from UBC mesh and property files with:

```bash
python -m UBC_util.UBC_grid_modeling --config UBC_util/UBC_config.yaml
```

`UBC_util/load_ubc_models.py` and `UBC_util/ers_to_UBC.py` provide UBC model
loading and ER Mapper-to-UBC conversion tools. Inspect their current CLIs with
`python -m UBC_util.load_ubc_models --help` and
`python -m UBC_util.ers_to_UBC --help`.

## SLURM Utilities

SLURM batch launchers are provided in `Util/`:

- `Util/run_modeling_over_shapefile_area_fixed_dx.sbatch` runs array-based
  modeling jobs with fixed `dx`/`dy` and deterministic tiling over a full map
  extent.
- `Util/run_modeling_over_shapefile_area_random_dx.sbatch` runs array-based
  modeling with randomized grid spacing and tile selection per task to generate
  multi-scale datasets.

They default to `config.local.yaml` and should be submitted from the repository
root. Create the log directory before submitting a Slurm job.

## Repository layout

- `main.py`: end-to-end workflow entry point.
- `config.example.yaml`: portable configuration template.
- `GravMagfft2DGauss/`: FFT forward-model implementation.
- `shape_to_3D/`: geological volume construction and deformation.
- `Physical_rock_properties/`: lithofacies mapping and property sampling.
- `GridUtil/`: gridding, interpolation, and output postprocessing.
- `Plotting/`: diagnostic and standalone plotting utilities.
- `UBC_util/`: UBC mesh/property workflows and conversion tools.
- `Util/`: validation, compatibility, geometry, CRS, path, random-seed, and
  batch-launch helpers.
- `tests/`: regression test suite.
- `Docs/`: Sphinx configuration and documentation sources.

## References

Bellefleur, G., Boulanger, O., Map2GeoModelGravMag: A Python framework for generating synthetic 3D geological 
models and gravity–magnetic datasets from geological maps. SoftwareX (submitted).

Boulanger, O., 2024. 2D fast Fourier transform analytical solutions in all space for all gravity and magnetic 
components. Geophysical Prospecting, 72(2), pp.809-832. https://doi.org/10.1111/1365-2478.13427.


## License

This project is licensed under the MIT License. See `LICENSE`.
