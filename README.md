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


## License and copyright

This project is licensed under the Apache 2.0 License. See `LICENSE`.

© His Majesty the King in Right of Canada as represented by the Minister of Natural Resources, 2026

---

# Version française

# Map2GeoModelGravMag

Map2GeoModelGravMag génère des jeux de données synthétiques gravimétriques et
magnétiques à partir de polygones géologiques. Il rastérise la géologie de
surface, construit un modèle lithologique 3D pouvant être déformé, échantillonne
les propriétés des roches et exécute une modélisation directe fondée sur la FFT.
Les sorties sont conçues pour les flux de travail d'apprentissage automatique et
comprennent les tableaux modélisés, les coordonnées spatiales, les masques, les
données de reproductibilité et un instantané de la configuration effective.

## Fonctionnalités

- Rastérise les unités géologiques cartographiées et les projette dans un modèle
  catégoriel 3D.
- Applique une déformation géologique 2D et 3D facultative et reproductible.
- Échantillonne la densité et la susceptibilité magnétique selon la classe
  généralisée de roche.
- Exécute des modèles directs gravimétriques seulement, magnétiques seulement ou
  combinés avec Gauss-FFT.
- Compare facultativement les champs modélisés aux rasters TMI/RTP et Gz observés.
- Reprojette les rasters observés dans le SCR du modèle et conserve les masques
  de validité.
- Exporte des surfaces 2D découpées ou des volumes 3D complets de propriétés vers
  des archives NumPy.
- Produit facultativement des diagnostics PDF et des sorties PyVista/VTK.

## Prérequis

- Python 3.10 ou 3.11
- Les paquets Python énumérés dans `requirements.txt`
- Un jeu de données vectorielles géologiques lisible par GeoPandas
- Une feuille de calcul mettant en correspondance les codes des unités
  géologiques sources avec le schéma de lithofaciès `10_classes` pris en charge

Les jeux de données d'entrée ne sont pas inclus dans ce dépôt.
`config.example.yaml` est préconfiguré pour le jeu de données d'exemple
ci-dessous. Téléchargez ce jeu de données et placez ses fichiers dans les
sous-répertoires `data/` indiqués dans la documentation.

Un jeu de données d'exemple est disponible à l'adresse suivante : Bellefleur,
G., 2026. *Map2GeoModelGravMag Reproducibility Dataset: Snow Lake
Gravity–Magnetic Modelling Example* [jeu de données]. Zenodo.
[https://doi.org/10.5281/zenodo.20723118](https://doi.org/10.5281/zenodo.20723118).

## Installation

Map2GeoModelGravMag est distribué uniquement sous forme de code source. Clonez
ou téléchargez le dépôt, puis exécutez les commandes ci-dessous depuis sa racine.

Depuis la racine du dépôt :

```bash
python -m venv .venv
```

Activez l'environnement dans Windows PowerShell :

```powershell
.\.venv\Scripts\Activate.ps1
```

Ou sous Linux/macOS :

```bash
source .venv/bin/activate
```

Installez ensuite les dépendances d'exécution, de test et de documentation :

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Configuration

Créez une configuration locale à partir du modèle portable :

```powershell
Copy-Item config.example.yaml config.local.yaml
```

Sous Linux/macOS, utilisez plutôt
`cp config.example.yaml config.local.yaml`. Les fichiers de configuration locaux
correspondant à `config.local.yaml` sont ignorés par Git.

Vérifiez au minimum les paramètres suivants dans le fichier copié :

| Paramètre | Rôle |
| --- | --- |
| `infile` | Fichier vectoriel de géologie. |
| `crs` | SCR faisant autorité pour les limites de l'interface en ligne de commande, la géologie, les coordonnées du modèle et les sorties. |
| `path_output` | Destination des fichiers `.npz`, `.log` et des fichiers de graphiques facultatifs nommés par UUID; le répertoire est créé automatiquement. |
| `file_with_natmap_classes` | Feuille de calcul mettant en correspondance les codes géologiques sources avec les classes modélisées. |
| `key_column` | Colonne des codes d'unités géologiques dans la table de correspondance. |
| `value_column` | Colonne des lithofaciès généralisés. |
| `swap_rock_type_coding` | Correspondance obligatoire des substitutions de codes sources, comme `{P2: ulmaf}`; utilisez `{}` pour n'appliquer aucune substitution. |
| `mag_modeling_methods` | Méthodes magnétiques à exécuter; utilisez `[]` pour ne lancer aucun modèle magnétique. |
| `gravi_modeling_methods` | Méthodes gravimétriques à exécuter; utilisez `[]` pour ne lancer aucun modèle gravimétrique. |
| `save_output_grid_mode` | `2d` pour des tranches de propriétés en surface ou `3d` pour les volumes complets découpés de propriétés. |

Les codes sources ou les classes de destination non valides dans
`swap_rock_type_coding` interrompent l'exécution et produisent une erreur
explicite dans le fichier de configuration.

## Démarrage rapide

Exécutez le flux de travail principal en indiquant une zone d'intérêt (AOI), les
dimensions horizontales des cellules et la marge horizontale de modélisation :

```bash
python main.py --config config.local.yaml --minx 425500 --miny 6065500 --maxx 438300 --maxy 6078300 --dx 50 --dy 50 --hpadding 500
```

Les arguments de l'interface en ligne de commande sont les suivants :

- `--config`, `-c` : fichier de configuration YAML.
- `--minx`, `--miny`, `--maxx`, `--maxy` : limites externes des cellules de la
  zone d'intérêt (AOI), avant l'ajout d'une marge.
- `--dx`, `--dy` : dimensions horizontales des cellules en mètres; les deux
  valeurs doivent être fournies.
- `--hpadding` : marge de modélisation en mètres, ajoutée sur chacun des côtés
  horizontaux et retirée des produits exportés de l'AOI.
- `--random_seed` : valeur facultative propre à l'exécution qui remplace la
  valeur de départ aléatoire configurée.
- `--grid_spacing` : ancien alias isotrope de `--dx value --dy value`.

Les dimensions de la zone d'intérêt doivent être des multiples exacts des
dimensions de cellule correspondantes. De même, `hpadding` doit représenter un
nombre entier de cellules à la fois pour `dx` et `dy`. Les tableaux horizontaux
emploient l'ordre `(ny, nx)`, la ligne 0 se trouve à la limite sud et les vecteurs
de coordonnées enregistrés contiennent les centres des cellules.

## Paramètres de modélisation — Méthodes directes prises en charge

Identifiants des méthodes magnétiques :

| ID | Méthode |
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

Identifiants des méthodes gravimétriques :

| ID | Méthode |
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

## Contrôle de la qualité des champs observés

Les rasters des champs observés sont facultatifs et servent à comparer, à des
fins de contrôle de la qualité, les réponses gravimétriques et magnétiques
modélisées. Lorsque la déformation géométrique est activée, la déformation
correspondante est aussi appliquée aux données observées afin qu'elles demeurent
calées spatialement sur les données modélisées :

- Activez les données magnétiques avec `use_and_plot_field_mag: 1`.
  `path_input_mag` doit contenir les données TMI/RTP observées et
  `mag_component_to_plot` doit valoir `1`.
- Activez les données gravimétriques avec `use_and_plot_field_gravi: 1`.
  `path_input_gravi` doit contenir les données Gz observées et
  `gravi_component_to_plot` doit valoir `1`.
- La méthode modélisée 1 doit être activée pour chaque modalité observée.

Définissez `field_mag_crs` ou `field_gravi_crs` lorsque le SCR configuré doit
remplacer les métadonnées raster manquantes ou erronées. Sinon, le SCR intégré
au raster est utilisé.

Un échantillon est valide seulement s'il est fini, n'est pas masqué par le
raster et est supérieur à `default_mag_value` ou à `default_gravi_value`. Les
cellules non valides sont remplies uniquement pour la déformation et le
traitement de Fourier, puis rétablies à `NaN` dans les produits exportés des
champs observés.

## Sorties

Chaque exécution utilise un UUID comme nom de base et écrit un journal ainsi
qu'une archive NumPy `.npz` sous `path_output`. Les produits PDF et VTK
facultatifs utilisent le même nom de base.

Les entrées importantes de l'archive comprennent :

- `lf10_3D`, `density_3D` et `susc_3D` : tranches de surface en mode `2d` ou
  volumes complets limités à la Terre en mode `3d`. Une propriété physique non
  disponible est stockée sous forme de valeurs `NaN`.
- `gravfields` et `magfields` : composantes modélisées ordonnées selon les listes
  correspondantes de méthodes configurées.
- `simgrav_tilt`, `simmag_tilt` ainsi que les dérivées et les tableaux
  d'inclinaison facultatifs des champs observés.
- `fieldmag`, `fieldgravi`, `fieldmag_valid_mask` et `fieldgravi_valid_mask` pour
  les flux de travail utilisant des champs observés.
- `modeled_method_name_map` et les indicateurs de disponibilité `has_*` pour
  interpréter les produits facultatifs de manière sûre.
- `model_crs` et les champs de provenance du SCR des rasters observés.
- `x_coords*`, `y_coords*`, `z_coords*`, les limites de l'AOI et du découpage,
  les dimensions des cellules, la marge et les métadonnées de calage de la grille.
- `params`, `replay_2D`, `seed_3D`, `npz_schema_version` et
  `npz_requires_allow_pickle`.

L'archive conserve des valeurs d'objets Python pour assurer la compatibilité
avec les projets en aval. Chargez uniquement les sorties fiables du flux de
travail avec `allow_pickle=True` :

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

Sphinx AutoAPI génère la documentation de référence de l'API à partir des
docstrings du code source. Générez la documentation depuis la racine du dépôt
avec la même commande stricte que celle utilisée par l'intégration continue :

```bash
python -m sphinx -M html Docs Docs/_build -W --keep-going
```

Ouvrez `Docs/_build/html/index.html` une fois la génération terminée. Sous
Windows, vous pouvez également exécuter `.\make.bat html` depuis le répertoire
`Docs`.

## Tests

Exécutez la suite complète de tests de régression depuis la racine du dépôt :

```bash
python -m pytest
```

GitHub Actions exécute les tests et la génération stricte de la documentation à
chaque poussée et à chaque demande de tirage.

## Outils de grille UBC

Les outils dans `UBC_util/` offrent une prise en charge de haut niveau des
modèles de grille de style UBC. Ils permettent notamment de charger et de
préparer des modèles de densité et de susceptibilité magnétique au format de
grille UBC afin que ces propriétés puissent être utilisées directement dans le
flux de travail de modélisation.

Le dossier comprend des scripts pour les entrées-sorties des modèles, la
configuration fondée sur une grille et le conditionnement de base des modèles,
ainsi qu'un fichier `UBC_config.yaml` réservé aux paramètres UBC. Exécutez la
modélisation directe à partir des fichiers de maillage et de propriétés UBC avec :

```bash
python -m UBC_util.UBC_grid_modeling --config UBC_util/UBC_config.yaml
```

`UBC_util/load_ubc_models.py` et `UBC_util/ers_to_UBC.py` fournissent des outils
de chargement de modèles UBC et de conversion d'ER Mapper vers UBC. Consultez
leurs interfaces en ligne de commande actuelles avec
`python -m UBC_util.load_ubc_models --help` et
`python -m UBC_util.ers_to_UBC --help`.

## Outils SLURM

Des lanceurs de tâches SLURM sont fournis dans `Util/` :

- `Util/run_modeling_over_shapefile_area_fixed_dx.sbatch` exécute des tâches de
  modélisation en tableau avec des valeurs `dx`/`dy` fixes et un découpage
  déterministe sur toute l'étendue de la carte.
- `Util/run_modeling_over_shapefile_area_random_dx.sbatch` exécute une
  modélisation en tableau avec un espacement de grille et une sélection de tuile
  aléatoires pour chaque tâche afin de produire des jeux de données multiéchelles.

Par défaut, ils utilisent `config.local.yaml` et doivent être soumis depuis la
racine du dépôt. Créez le répertoire des journaux avant de soumettre une tâche
Slurm.

## Organisation du dépôt

- `main.py` : point d'entrée du flux de travail de bout en bout.
- `config.example.yaml` : modèle de configuration portable.
- `GravMagfft2DGauss/` : mise en œuvre du modèle direct par FFT.
- `shape_to_3D/` : construction et déformation du volume géologique.
- `Physical_rock_properties/` : mise en correspondance des lithofaciès et
  échantillonnage des propriétés.
- `GridUtil/` : mise en grille, interpolation et post-traitement des sorties.
- `Plotting/` : outils de visualisation diagnostique et autonome.
- `UBC_util/` : flux de travail et outils de conversion des maillages et des
  propriétés UBC.
- `Util/` : validation, compatibilité, géométrie, SCR, chemins, valeurs de départ
  aléatoires et outils de lancement par lots.
- `tests/` : suite de tests de régression.
- `Docs/` : configuration de Sphinx et sources de la documentation.

## Références

Bellefleur, G., Boulanger, O., Map2GeoModelGravMag: A Python framework for generating synthetic 3D geological
models and gravity–magnetic datasets from geological maps. SoftwareX (submitted).

Boulanger, O., 2024. 2D fast Fourier transform analytical solutions in all space for all gravity and magnetic
components. Geophysical Prospecting, 72(2), pp.809-832. https://doi.org/10.1111/1365-2478.13427.

## Licence et droits d'auteur

Ce projet est distribué sous licence Apache 2.0. Consultez `LICENSE`.

© Sa Majesté le Roi du chef du Canada représenté par le ministre des Ressources naturelles, 2026
