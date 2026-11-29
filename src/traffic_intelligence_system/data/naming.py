from pathlib import Path


def relative_stem(path: Path, base_dir: Path) -> str:
    return str(path.relative_to(base_dir).with_suffix("").as_posix())


def make_unique_stem(prefix: str, rel_stem: str) -> str:
    return f"{prefix}__{rel_stem.replace('/', '__')}"
