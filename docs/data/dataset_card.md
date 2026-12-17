# Dataset Card — traffic_v1

## Overview

`traffic_v1` is a five-class object-detection dataset assembled for the Traffic Intelligence System project. It combines remapped annotations from **UA-DETRAC** (road vehicles) and **CityPersons** (pedestrians) in Ultralytics YOLO format. This is a derived dataset; it is **not** a newly collected or independently licensed image corpus.

- **Images:** 53,141
- **Bounding boxes:** 407,140
- **Classes:** `car`, `van`, `bus`, `others`, `person`
- **Final dataset:** `data/processed/traffic_v1/`
- **Split manifest:** `data/manifests/group_splits_v1.csv`
- **Configuration:** `configs/data.yaml`

These figures come from the recorded group-split manifest summary. Compare them against `docs/data/stats_traffic_v1.md` and the output of `scripts/validate_dataset.py` before publishing results.

## Sources and usage rights

| Source | Role | Original split usage | Licensing note |
|---|---|---|---|
| UA-DETRAC | `car`, `van`, `bus`, `others` | Original train → final train/val; original test → final test | Verify the dataset's original terms and any redistribution restrictions with its provider before sharing images or derivatives. |
| CityPersons | `person` | Original train → final train/val; original validation → final test | Verify the CityPersons and underlying Cityscapes terms; do not assume redistribution or commercial use is permitted. |

Source acquisition details and local storage policy: [data/README.md](../../data/README.md). This repository should version code, documentation, and the small split manifest—not raw images, interim labels, or the built dataset.

**License status:** Source-specific permission and redistribution rights have not been independently verified in this documentation. No license is granted here for third-party data.

## Class mapping

| ID | Name | Source | Description |
|---:|---|---|---|
| 0 | `car` | UA-DETRAC | Passenger cars |
| 1 | `van` | UA-DETRAC | Vans |
| 2 | `bus` | UA-DETRAC | Buses |
| 3 | `others` | UA-DETRAC | Other mapped vehicle category |
| 4 | `person` | CityPersons | Pedestrians |

See `configs/data.yaml` for the exact original-to-final class-ID mapping. Each label row follows YOLO detection format: `class_id x_center y_center width height`, with normalized coordinates.

## Leakage-aware split policy

The unit of assignment is **not an individual image**. A complete UA-DETRAC video sequence or a complete CityPersons city belongs to one final split. This avoids closely related frames or locations leaking between training and evaluation.

| Source | Final train | Final validation | Final test | Grouping |
|---|---|---|---|---|
| UA-DETRAC | 28 sequences / 29,202 images | 4 sequences / 5,172 images | 13 original test sequences / 15,292 images | Video sequence (`MVI_...`) |
| CityPersons | 15 cities / 2,429 images | 3 cities / 546 images | 3 original validation cities / 500 images | City |

- UA-DETRAC's original test sequences remain the final test set.
- CityPersons' official **test** split is excluded because its labels are unavailable in this workflow. The labeled official **validation** split (`frankfurt`, `lindau`, `munster`) serves as the final test set.
- CityPersons' original training cities are partitioned by city; UA-DETRAC's original training sequences are partitioned by sequence.
- The committed CSV manifest is the **authoritative assignment**. The configured seed (initially `42`) and `StratifiedGroupKFold` produce a candidate split; regenerate the manifest only intentionally, and document any seed or policy changes.
- Stratification uses a representative rare-class label per image and is approximate; group boundaries take precedence over perfect class proportions.

## Final recorded statistics

### Images and groups

| Split | Groups | Images |
|---|---:|---:|
| Train | 43 | 31,631 |
| Validation | 7 | 5,718 |
| Test | 16 | 15,792 |
| **Total** | **66** | **53,141** |

### Bounding boxes by class

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| `car` | 173,626 | 48,395 | 95,079 | 317,100 |
| `van` | 16,270 | 5,241 | 6,485 | 27,996 |
| `bus` | 18,688 | 2,607 | 12,965 | 34,260 |
| `others` | 1,176 | 113 | 1,368 | 2,657 |
| `person` | 16,931 | 4,043 | 4,153 | 25,127 |
| **Total** | **226,691** | **60,399** | **120,050** | **407,140** |

For the generated audit report, see [stats_traffic_v1.md](stats_traffic_v1.md). If it differs from this table, investigate before treating the dataset as final.

## Reproduction

From the repository root, after obtaining the source datasets and setting paths in `configs/data.yaml`:

```powershell
uv run --no-sync python scripts/build_interim.py --source all
uv run --no-sync python scripts/make_split.py
uv run --no-sync python scripts/build_dataset.py
uv run --no-sync python scripts/validate_dataset.py
```

For an **intentional rebuild** of an already existing processed dataset, use `--overwrite` with `build_dataset.py` only after checking the destination and preserving anything you need. Do not overwrite raw data.

The builder creates **absolute symlinks** to original images and copies the normalized interim label files. Therefore the processed dataset depends on the raw image locations remaining available. On Windows, symlink creation may require Developer Mode or appropriate permissions.

A successful validator should print `OK: 7 checks passed`. The checks cover group isolation, class presence, instance conservation, image/label pairing, unique stems, symlink integrity, and label values. This does not by itself establish model accuracy or source licensing.

Optional Ultralytics configuration check:

```powershell
uv run --no-sync python -c "from ultralytics.data.utils import check_det_dataset; d=check_det_dataset('data/processed/traffic_v1/data.yaml'); print(d['nc'], d['names'])"
```

## Known limitations and caveats

1. **Domain shift:** CityPersons images originate from a vehicle-mounted, moving-camera setting, while the intended traffic monitoring application may use fixed CCTV cameras. Pedestrian test performance may not generalize to deployment.
2. **Small pedestrian evaluation subset:** The final CityPersons-derived test set has only **500 images**, drawn from its official validation split.
3. **Severe class imbalance:** `others` has **2,657 of 407,140 boxes (~0.65%)** and just **113 validation boxes**. Aggregate metrics can obscure poor minority-class performance.
4. **Historical count discrepancy:** Earlier conversion notes record **seven missing `car` instances** relative to an earlier source tally; the cause has not been established. The figures above are the recorded pipeline totals, not a claim that this discrepancy is resolved.
5. **Group-level generalization is not domain generalization:** Isolation prevents shared sequences/cities across splits but does not remove differences in weather, cameras, scene composition, or annotation conventions.
6. **Dependency on raw paths:** Broken image symlinks are possible if raw images are moved.
7. **Reproducibility:** Re-running split generation with different library versions or a changed seed may change assignments. Keep the committed manifest as the reference.
8. **Rights and privacy:** Respect source terms and review privacy/operational suitability before distributing images or deploying a model trained on them.

## Intended use

Research, prototyping, and benchmarking of a multi-class traffic object detector, with source attribution and appropriate rights checks. Not a validated safety-critical or production-ready surveillance model.
