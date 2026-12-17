# Data Pipeline — Reproduction and Audit

This guide documents the data workflow for the Traffic Intelligence System. It complements the [dataset card](dataset_card.md) and [data directory README](../../data/README.md).

## Pipeline overview

1. **Raw:** Obtain UA-DETRAC and CityPersons from their respective providers, respecting usage restrictions.
2. **Interim:** Convert source annotations into the common five-class YOLO format, without modifying raw data.
3. **Manifest:** Assign complete UA-DETRAC sequences and CityPersons cities to final train/validation/test splits.
4. **Processed:** Symlink raw images and copy interim labels into a YOLO-compatible directory tree.
5. **Validation:** Run seven invariant checks.
6. **Audit:** Generate a readable statistical report.

## How to reproduce

Run all commands from the repository root. Confirm that `configs/data.yaml` points to the datasets present on your machine.

### 1. Build interim labels

```powershell
uv run --no-sync python scripts/build_interim.py --source all
```

This writes converted `.txt` labels under `data/interim/<source>/<raw_split>/`. Images remain under `data/raw/`. CityPersons' unlabeled official test split is not converted.

### 2. Generate the group manifest

```powershell
uv run --no-sync python scripts/make_split.py
```

This writes `data/manifests/group_splits_v1.csv`. The manifest is versioned and should not be regenerated casually: changing seed, configuration, or dependency versions can change group assignments.

### 3. Materialize the final dataset

```powershell
uv run --no-sync python scripts/build_dataset.py
```

The output is `data/processed/traffic_v1/`. If the output already exists and an intentional rebuild is needed, first inspect it and then use:

```powershell
uv run --no-sync python scripts/build_dataset.py --overwrite
```

**Caution:** `--overwrite` removes the existing output directory after planning and safety checks. Never point it at raw or interim data.

### 4. Validate invariants

```powershell
uv run --no-sync python scripts/validate_dataset.py
```

Expected success message: `OK: 7 checks passed`. Validation covers group isolation, presence of all five classes in each split, per-class box-count conservation, image/label pairing, unique stems, symlink integrity, and label validity.

### 5. Generate the statistics report

```powershell
uv run --no-sync python scripts/audit_dataset.py --root data/processed/traffic_v1 --layout type-first --splits train val test --names-from data/processed/traffic_v1/data.yaml --out docs/data/stats_traffic_v1.md --title "Dataset Statistics: traffic_v1"
```

The generated report should be checked against the manifest totals: **53,141 images** and **407,140 boxes**. A mismatch is a debugging signal, not something to silently correct in the documentation.

### 6. Check Ultralytics configuration compatibility

```powershell
uv run --no-sync python -c "from ultralytics.data.utils import check_det_dataset; d=check_det_dataset('data/processed/traffic_v1/data.yaml'); print(d['nc'], d['names'])"
```

The expected class count is `5`. This is a configuration/path check, not an end-to-end training test.

### 7. Optional sample visualization

```powershell
uv run --no-sync python scripts/visualize_samples.py --help
```

Use the options supported by the installed script to inspect representative annotations. Existing visual examples, if present, are under `docs/figures/`.

## Recorded split totals

| Split | Groups | Images | Boxes |
|---|---:|---:|---:|
| Train | 43 | 31,631 | 226,691 |
| Validation | 7 | 5,718 | 60,399 |
| Test | 16 | 15,792 | 120,050 |
| **Total** | **66** | **53,141** | **407,140** |

See [stats_traffic_v1.md](stats_traffic_v1.md) for the generated audit and [dataset_card.md](dataset_card.md) for class-level counts, source caveats, and split rationale.

## Operational notes

- Raw datasets and built data are local artifacts; commit only code, small manifests, and documentation.
- On Windows, creating image symlinks may require Developer Mode or suitable privileges.
- Absolute symlinks must be rebuilt if raw files are moved or copied to another machine.
- The dataset is heavily imbalanced; particularly `others` is rare.
- The official CityPersons test split is not included because it has no usable labels in this workflow.
- A successful validator does not certify source licensing or real-world model performance.
