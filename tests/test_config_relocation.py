from pathlib import Path

import pytest

import plattli


@pytest.mark.parametrize("writer_type", [plattli.BulkWriter, plattli.CompactingWriter])
def test_config_relocation(tmp_path, writer_type):
    root = tmp_path / "run"
    root.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(root)
    (root / "config.json").write_text('{"source": "run"}')
    kwargs = {"hotsize": 2} if writer_type is plattli.CompactingWriter else {}
    writer_type(alias, **kwargs).finish(zip=False)
    link = Path("plattli/config.json")
    assert (root / link).readlink() == Path("../config.json")
    moved = root.rename(tmp_path / "renamed")
    with plattli.Reader(moved) as reader:
        assert reader.config() == {"source": "run"}

    (moved / link).unlink()
    (moved / link).symlink_to(root / "config.json")
    with plattli.Reader(moved) as reader:
        assert reader.config() == {"source": "run"}
