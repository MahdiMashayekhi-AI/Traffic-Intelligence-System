from pathlib import Path

import pytest
import yaml

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "data.yaml"


@pytest.fixture
def valid_config() -> dict:
    # Reuse the repository's existing schema instead of guessing its class key.
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg["split"] = {
        "seed": 42,
        "manifest": "data/manifests/group_splits_v1.csv",
        "rare_class_priority": ["others", "bus", "van", "person", "car"],
    }
    cfg["dataset"] = {"name": "traffic_v1"}
    cfg["sources"]["ua_detrac"]["split_policy"] = {
        "train_from": "train",
        "test_from": "test",
        "val_n_splits": 7,
    }
    cfg["sources"]["citypersons"]["split_policy"] = {
        "train_from": "train",
        "test_from": "val",
        "val_n_splits": 6,
    }
    return cfg


def _load(cfg: dict, tmp_path: Path) -> dict:
    from traffic_intelligence_system.data.config import load_data_config

    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return load_data_config(path)


def test_extended_config_accepts_valid_settings(valid_config: dict, tmp_path: Path):
    result = _load(valid_config, tmp_path)
    assert result["split"]["seed"] == 42
    assert result["split"]["rare_class_priority"] == [
        "others",
        "bus",
        "van",
        "person",
        "car",
    ]
    assert result["dataset"]["name"] == "traffic_v1"
    assert result["sources"]["ua_detrac"]["split_policy"]["val_n_splits"] == 7
    assert result["sources"]["citypersons"]["split_policy"]["test_from"] == "val"


def test_extended_config_accepts_real_config():
    from traffic_intelligence_system.data.config import load_data_config

    result = load_data_config(CONFIG_PATH)
    assert result["dataset"]["name"] == "traffic_v1"
    assert "split" in result
    for source in result["sources"].values():
        assert "split_policy" in source


@pytest.mark.parametrize("key", ["split", "dataset"])
def test_extended_config_requires_top_level_sections(valid_config, tmp_path, key):
    del valid_config[key]
    with pytest.raises(ValueError):
        _load(valid_config, tmp_path)


@pytest.mark.parametrize("seed", ["42", 4.2, True])
def test_extended_config_rejects_non_integer_seed(valid_config, tmp_path, seed):
    valid_config["split"]["seed"] = seed
    with pytest.raises(ValueError):
        _load(valid_config, tmp_path)


@pytest.mark.parametrize("manifest", ["", 123])
def test_extended_config_rejects_invalid_manifest(valid_config, tmp_path, manifest):
    valid_config["split"]["manifest"] = manifest
    with pytest.raises(ValueError):
        _load(valid_config, tmp_path)


@pytest.mark.parametrize(
    "priority",
    [
        ["others", "bus", "van", "car"],
        ["others", "bus", "van", "person", "car", "car"],
        ["others", "bus", "van", "person", "truck"],
        "others,bus,van,person,car",
    ],
)
def test_extended_config_requires_exact_class_permutation(
    valid_config, tmp_path, priority
):
    valid_config["split"]["rare_class_priority"] = priority
    with pytest.raises(ValueError):
        _load(valid_config, tmp_path)


@pytest.mark.parametrize("name", ["", 123])
def test_extended_config_rejects_invalid_dataset_name(valid_config, tmp_path, name):
    valid_config["dataset"]["name"] = name
    with pytest.raises(ValueError):
        _load(valid_config, tmp_path)


@pytest.mark.parametrize("source", ["ua_detrac", "citypersons"])
def test_extended_config_requires_policy_for_every_source(valid_config, tmp_path, source):
    del valid_config["sources"][source]["split_policy"]
    with pytest.raises(ValueError):
        _load(valid_config, tmp_path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("train_from", "unknown"),
        ("test_from", "unknown"),
        ("test_from", "train"),
        ("val_n_splits", 1),
        ("val_n_splits", "7"),
        ("val_n_splits", 2.5),
    ],
)
def test_extended_config_rejects_invalid_split_policy(
    valid_config, tmp_path, field, value
):
    valid_config["sources"]["ua_detrac"]["split_policy"][field] = value
    with pytest.raises(ValueError):
        _load(valid_config, tmp_path)


@pytest.mark.parametrize("section", ["split", "dataset"])
def test_rejects_invalid_section_type(valid_config, tmp_path, section):
    valid_config[section] = None

    with pytest.raises(ValueError):
        _load(valid_config, tmp_path)


@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("split", "seed"),
        ("split", "manifest"),
        ("split", "rare_class_priority"),
        ("dataset", "name"),
    ],
)
def test_rejects_missing_nested_keys(valid_config, tmp_path, section, key):
    del valid_config[section][key]

    with pytest.raises(ValueError):
        _load(valid_config, tmp_path)


def test_rejects_non_string_class_priority(valid_config, tmp_path):
    valid_config["split"]["rare_class_priority"] = ["others", "bus", 12, "person", "car"]

    with pytest.raises(ValueError):
        _load(valid_config, tmp_path)


@pytest.mark.parametrize("policy", [None, [], "invalid", 123])
def test_rejects_invalid_split_policy_type(valid_config, tmp_path, policy):
    valid_config["sources"]["ua_detrac"]["split_policy"] = policy

    with pytest.raises(ValueError):
        _load(valid_config, tmp_path)


@pytest.mark.parametrize(
    "key",
    ["train_from", "test_from", "val_n_splits"],
)
def test_rejects_missing_split_policy_keys(valid_config, tmp_path, key):
    del valid_config["sources"]["ua_detrac"]["split_policy"][key]

    with pytest.raises(ValueError):
        _load(valid_config, tmp_path)


@pytest.mark.parametrize(
    "name",
    ["../raw", "..", ".", "/data/raw", "C:/data/raw", r"..\raw"],
)
def test_rejects_unsafe_dataset_name(valid_config, tmp_path, name):
    valid_config["dataset"]["name"] = name

    with pytest.raises(ValueError):
        _load(valid_config, tmp_path)


@pytest.mark.parametrize(
    "classes",
    [
        ["car", "car"],
        ["car", 12],
        ["car", ""],
    ],
)
def test_rejects_invalid_class_list(valid_config, tmp_path, classes):
    valid_config["classes"] = classes
    valid_config["split"]["rare_class_priority"] = classes.copy()

    with pytest.raises(ValueError):
        _load(valid_config, tmp_path)
