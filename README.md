# Traffic Intelligence System

A computer vision project for vehicle and pedestrian detection, tracking, and traffic analytics, starting with reproducible dataset preparation.

**Current stage:** dataset auditing, label conversion, and visual inspection are implemented. Detection, tracking, counting, heatmaps, and the dashboard are planned; their modules are currently scaffolding.

## Overview

Traffic Intelligence System brings UA-DETRAC vehicle annotations and CityPersons pedestrian annotations into a shared five-class schema. The data pipeline keeps source files unchanged, generates consistently named interim labels, and checks that conversion preserves label-file and per-class instance counts.

The longer-term goal is to turn traffic video into detections, tracked objects, and interpretable traffic statistics. The current repository provides the data preparation foundation for that work.

### Available now

- **Dataset audits:** inspect YOLO labels, image-label pairing, and class distributions, then export Markdown statistics reports.
- **Configurable conversion:** define source layouts, splits, filename prefixes, and class mappings in one YAML file.
- **Traceable interim labels:** derive filenames from source prefixes and relative paths, with collision detection and rejection of unknown class IDs.
- **Conservation checks:** compare output label-file counts and mapped per-class instance counts with the raw inputs.
- **Visual inspection:** overlay converted labels on raw images and generate reproducible sample grids by class.
- **Development checks:** pytest tests, Ruff linting and formatting, and GitHub Actions CI.

## Quick start

### 1. Set up the environment

Requirements: **Python 3.12**, **uv**, and Git. Run commands from the repository root.

```powershell
git clone https://github.com/MahdiMashayekhi-AI/Traffic-Intelligence-System.git
cd Traffic-Intelligence-System
```

For the implemented data tools and tests, use the same focused environment setup as CI:

```powershell
uv sync --only-group dev --only-group data-tools
uv pip install --no-deps -e .
```

To install the full declared project environment instead:

```powershell
uv sync
```

The full environment includes PyTorch, Ultralytics, OpenCV, FiftyOne, Streamlit, and SQLAlchemy. The project configuration selects the CUDA 12.8 PyTorch index on Windows and the CPU index on Linux. A GPU is not required for the data preparation workflow below.

Subsequent commands use `--no-sync` to run in the environment you have prepared.

### 2. Prepare the source datasets

Download the dataset variants described in [Dataset documentation](data/README.md) and arrange them as follows:

```text
data/raw/
├── ua_detrac/
│   ├── data.yaml
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
└── citypersons/
    ├── data.yaml
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── labels/
        ├── train/
        └── val/
```

**Check the raw label IDs before conversion.** The default configuration targets this project's existing dataset copies: UA-DETRAC vehicle classes have already been merged to IDs `0–3`, and CityPersons person labels use ID `4`. A fresh download may use a different schema. Adjust the source mappings in [configs/data.yaml](configs/data.yaml) to match the actual labels, following the documented [label lineage](data/README.md#lineage).

Dataset files are downloaded separately and are excluded from version control.

### 3. Build interim labels

```powershell
uv run --no-sync python scripts/build_interim.py --source all
```

This converts the configured splits into `data/interim/<source>/<split>/` and verifies conservation for each converted split. Interim directories contain labels only; images remain in `data/raw/`.

| Source | Converted splits | Output filename prefix |
|---|---|---|
| UA-DETRAC | `train`, `test` | `ua__` |
| CityPersons | `train`, `val` | `city__` |

Select one source with `--source ua_detrac` or `--source citypersons`. Existing output splits are rejected by default; `--overwrite` deletes and rebuilds the selected split directories. Missing raw label directories produce warnings and are skipped, so review the command output for completeness.

### 4. Inspect the results

```powershell
uv run --no-sync python scripts/visualize_samples.py --source ua_detrac --split train --class-name van --n 6 --seed 0 --out outputs/ua_detrac_van.jpg
uv run --no-sync python scripts/visualize_samples.py --source citypersons --split train --class-name person --n 6 --seed 0 --out outputs/citypersons_person.jpg
```

These commands render interim annotations over the original images. A fixed seed makes sampling repeatable for unchanged inputs. See [Audits and conversion](docs/data/README.md) for raw audit commands and additional CLI behavior.

## Annotation previews

These grids illustrate dataset annotations rendered by the visualization tools; they are not model predictions.

**UA-DETRAC — samples containing vans**

![UA-DETRAC samples with converted bounding-box annotations](docs/figures/ua_detrac_van.jpg)

**CityPersons — pedestrian samples**

![CityPersons samples with converted bounding-box annotations](docs/figures/citypersons_person.jpg)

## Data configuration

[configs/data.yaml](configs/data.yaml) defines the raw, interim, and processed paths alongside each source's layout, splits, prefix, and class mapping. Relative paths are resolved from the working directory, so run the scripts from the repository root.

| Class ID | Class | Source |
|---|---|---|
| `0` | `car` | UA-DETRAC |
| `1` | `van` | UA-DETRAC |
| `2` | `bus` | UA-DETRAC |
| `3` | `others` | UA-DETRAC |
| `4` | `person` | CityPersons |

The current conversion preserves source splits. It does not create the planned `traffic_v1` training dataset or generate a new validation split.

### Known data limitations

- CityPersons test images have no annotations in the downloaded copy and are excluded from conversion.
- UA-DETRAC has no validation split in the downloaded copy. Future splitting must respect video sequence boundaries to avoid leakage.
- Seven UA-DETRAC car instances remain unaccounted for after historical class merging. Conversion checks against the current raw labels; it does not recover those instances.
- CityPersons' raw YAML declares `person` at ID `0`, while the local labels use ID `4`. The shared conversion configuration retains ID `4`.

See the [dataset audit](docs/data/dataset_audit.md) for evidence and unresolved issues.

## Repository structure

```text
configs/                         Dataset configuration and model/tracker placeholders
data/                            Local raw, interim, and processed data; dataset README
docs/data/                       Audit reports and reproduction instructions
docs/figures/                    Annotation previews
notebooks/                       Raw-data exploration
scripts/                         Audit, conversion, and visualization CLIs
src/traffic_intelligence_system/
├── data/                        Implemented data utilities
├── detection/                   Planned detection module
├── tracking/                    Planned tracking module
├── analytics/                   Planned counting and heatmap modules
└── dashboard/                   Planned dashboard module
tests/                           Automated tests for the data pipeline
```

## Development

Run the checks used by CI:

```powershell
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest
```

Optional Git hooks are configured for Ruff, large-file checks, and stripping notebook output:

```powershell
uv run --no-sync pre-commit install
```

Keep raw datasets unchanged and generated dataset files out of commits. When changing the conversion pipeline, update the relevant tests and data documentation together.

## Roadmap

- [x] Audit raw datasets and document provenance and label history.
- [x] Convert labels into a shared five-class schema with conservation checks.
- [x] Generate reproducible annotation previews.
- [ ] Create leakage-aware splits and assemble the processed `traffic_v1` dataset.
- [ ] Implement and evaluate vehicle and pedestrian detection.
- [ ] Add object tracking and traffic analytics, including counting and heatmaps.
- [ ] Build a dashboard for inspecting results.

## Documentation

| Resource | Contents |
|---|---|
| [Dataset documentation](data/README.md) | Sources, licenses, directory layout, and label lineage |
| [Audits and conversion](docs/data/README.md) | Commands to reproduce reports, interim labels, and sample grids |
| [Dataset audit](docs/data/dataset_audit.md) | Findings, provenance checks, and unresolved issues |
| [UA-DETRAC statistics](docs/data/audit_raw_ua_detrac.md) | Raw vehicle dataset statistics |
| [CityPersons statistics](docs/data/audit_raw_citypersons.md) | Raw pedestrian dataset statistics |

## License

Project code is released under the [MIT License](LICENSE), copyright © 2026 Mahdi Mashayekhi. External datasets have separate terms; consult the [dataset license notes](data/README.md#licenses) before using or redistributing them.
