"""torchfits.UnknownColumnError and torchfits.ColumnExistsError.

Both subclass KeyError and ValueError, the two types different table routes
raised before they were unified, so existing ``except`` clauses keep working.
"""

import numpy as np
import pytest

import torchfits


@pytest.fixture
def table_path(tmp_path):
    path = str(tmp_path / "t.fits")
    torchfits.table.write(
        path,
        {"a": np.arange(3, dtype=np.int32), "b": np.arange(3, dtype=np.float64)},
        overwrite=True,
    )
    return path


@pytest.mark.parametrize("cls", ["UnknownColumnError", "ColumnExistsError"])
def test_column_errors_keep_both_legacy_bases(cls):
    err_type = getattr(torchfits, cls)
    assert issubclass(err_type, KeyError)
    assert issubclass(err_type, ValueError)


def test_unknown_column_on_read_and_mutation_routes(table_path):
    for call in (
        lambda: torchfits.table.read(table_path, columns=["nope"]),
        lambda: torchfits.table.drop_columns(table_path, ["nope"]),
        lambda: torchfits.table.rename_columns(table_path, {"nope": "x"}),
        lambda: torchfits.table.append_rows(
            table_path, {"a": np.array([9], np.int32), "nope": [1.0]}
        ),
    ):
        with pytest.raises(torchfits.UnknownColumnError) as excinfo:
            call()
        assert "nope" in str(excinfo.value)
    assert torchfits.table.read(table_path).column_names == ["a", "b"]


def test_existing_column_name_on_insert_and_rename(table_path):
    with pytest.raises(torchfits.ColumnExistsError):
        torchfits.table.insert_column(table_path, "a", np.zeros(3, np.int32))
    with pytest.raises(torchfits.ColumnExistsError):
        torchfits.table.rename_columns(table_path, {"a": "b"})
    assert torchfits.table.read(table_path).column_names == ["a", "b"]
