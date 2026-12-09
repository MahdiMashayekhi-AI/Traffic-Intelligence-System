import re


def get_group_id(source: str, rel_stem: str) -> str:
    if source == "ua_detrac":
        pattern = r"(?P<seq>MVI_\d+)_frame(?P<frame>\d+)"
        match = re.match(pattern, rel_stem)
        if not match:
            raise ValueError(f"Invalid match: {rel_stem!r}")

        return match.group("seq")

    if source == "citypersons":
        city, separator, remaining = rel_stem.partition("/")

        if not city or not separator or not remaining:
            raise ValueError(f"Invalid unique stem: {rel_stem!r}")

        return city

    raise ValueError(f"Invalid source: {source!r}")


def group_id_from_unique_stem(
    unique_stem: str,
    prefix_to_source: dict[str, str],
) -> str:
    prefix, separator, remaining = unique_stem.partition("__")

    if not separator:
        raise ValueError(f"Invalid unique stem: {unique_stem!r}")

    if prefix not in prefix_to_source:
        raise ValueError(f"Invalid prefix: {prefix!r}")

    source = prefix_to_source[prefix]

    rel_stem = remaining.replace("__", "/")

    return get_group_id(source, rel_stem)
