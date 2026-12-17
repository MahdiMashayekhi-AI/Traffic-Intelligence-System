# Traffic Intelligence System — Data Directory

This directory holds local source data, converted annotations, reproducible split assignments, and the assembled YOLO dataset. Large datasets are **not** intended for Git.

## Directory layout

```text
data/
├── raw/
│   ├── ua_detrac/               # Original UA-DETRAC files (train/test)
│   └── citypersons/             # Original CityPersons files (train/val; unlabeled test excluded)
├── interim/
│   ├── ua_detrac/
│   │   ├── train/               # Converted YOLO labels only
│   │   └── test/
│   └── citypersons/
│       ├── train/
│       └── val/
├── manifests/
│   └── group_splits_v1.csv      # Versioned group → final split mapping
├── processed/
│   └── traffic_v1/
│       ├── images/
│       │   ├── train/           # Symlinks to raw images
│       │   ├── val/
│       │   └── test/
│       ├── labels/
│       │   ├── train/           # Copied interim labels
│       │   ├── val/
│       │   └── test/
│       └── data.yaml
└── README.md
```

Directory names and raw source layouts are governed by `configs/data.yaml`. The `interim` folders contain **labels, not copies of images**. Unique stems include source prefixes (`ua__...`, `city__...`) to prevent collisions.

## Sources and lineage

- **UA-DETRAC:** Vehicle detection source. Original train and test labels are converted to a common five-class scheme. Video sequence is the grouping unit.
- **CityPersons:** Pedestrian source. Original train and labeled validation data are converted; the official **test** split is excluded because labels are not available in this pipeline. City is the grouping unit.
- **Conversion:** `raw` → `interim` produces normalized, remapped YOLO `.txt` labels. Empty label files are retained where applicable.
- **Split:** `scripts/make_split.py` writes `manifests/group_splits_v1.csv` mapping each `(source, group_id)` to `train`, `val`, or `test`.
- **Build:** `scripts/build_dataset.py` combines raw images (via absolute symlinks) and interim labels (via copies) into `processed/traffic_v1`.

### Usage rights

Source images and annotations remain subject to their original providers' terms. The repository's software license, if any, does **not** automatically apply to UA-DETRAC or CityPersons/Cityscapes. Verify current acquisition, research/commercial-use, attribution, and redistribution terms with the respective providers. No redistribution permission is asserted by this document.

## Splits

The final split is **group-isolated**: a UA-DETRAC video sequence or a CityPersons city cannot appear in more than one split. UA-DETRAC's original test stays in final test; CityPersons' labeled original validation becomes final test. Validation groups are selected only from the original training portion of each source.

| Source | Train images | Val images | Test images |
|---|---:|---:|---:|
| UA-DETRAC | 29,202 | 5,172 | 15,292 |
| CityPersons | 2,429 | 546 | 500 |
| **Total** | **31,631** | **5,718** | **15,792** |

The checked-in manifest is the definitive split specification; do not manually move images between splits. Full policy, class mapping, statistics, and limitations: [Dataset card](../docs/data/dataset_card.md).

## Rebuild

Run from the repository root, after configuring the raw source paths:

```powershell
uv run --no-sync python scripts/build_interim.py --source all
uv run --no-sync python scripts/make_split.py
uv run --no-sync python scripts/build_dataset.py
uv run --no-sync python scripts/validate_dataset.py
```

If `interim` or `processed/traffic_v1` already exists, inspect the target before using the supported `--overwrite` option for the corresponding build script. Never delete or overwrite raw source files. A processed dataset that has moved to another computer may need to be rebuilt because its image symlinks target local absolute paths.

For the full workflow and audit report, see [docs/data/README.md](../docs/data/README.md) and [stats_traffic_v1.md](../docs/data/stats_traffic_v1.md).

## Version control policy

Commit the small CSV manifest, configuration, documentation, and source code. Do **not** commit `raw/`, `interim/`, `processed/`, model weights, or generated large artifacts. Check `git status` and `git diff --cached --stat` before every commit.
