from importlib.metadata import version

import rydchain


def test_version_matches_metadata() -> None:
    assert rydchain.__version__ == version("rydchain")
