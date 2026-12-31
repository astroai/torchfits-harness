"""``where=`` with formulas selects the rows of CFITSIO's row filter.

fitsio's ``FITS_HDU.where()`` hands its text to CFITSIO. Both get the same text here, but for
the words that are different: AND and OR, a power, and the parentheses that CFITSIO needs
around a bit mask.
"""

import numpy as np
import pytest

import torchfits.table as table
from torchfits_1x import IS_1X

fitsio = pytest.importorskip("fitsio")

pytestmark = pytest.mark.skipif(
    IS_1X, reason="where= of torchfits 1.x compares columns with literals only"
)

N = 20_000

#: The condition of torchfits, and that of CFITSIO where it is another one.
CONDITIONS = {
    "FLAGS & 4 == 0": "(FLAGS & 4) == 0",
    "FLAGS | 1 == 5": "(FLAGS | 1) == 5",
    "A > B": None,
    "NOT (A > B)": "!(A > B)",
    "A + B > 100": None,
    "A - 2 * B < -50": None,
    "A * B > 5000": None,
    "A % 7 == -3": None,
    "-A > B": None,
    "K + A > 1000": None,
    "FLUX / ERR > 5": None,
    "(RA - 150)**2 + (DEC - 2)**2 < 0.25": None,
    "angsep(RA, DEC, 150, 2) < 0.5": None,
    "sqrt(FLUX) > 4.5 AND GOOD": "sqrt(FLUX) > 4.5 && GOOD",
    "abs(A) > 900 OR B == A": "abs(A) > 900 || B == A",
    "log(ERR) < -0.5": None,
    "log10(ERR) < -1": None,
    "exp(-ERR) < 0.5": None,
    "sin(RA) > cos(DEC)": None,
    "tan(DEC) < 0": None,
    "arcsin(ERR) > 1": None,
    "arccos(ERR) > 1": None,
    "arctan(FLUX) > 1.5": None,
    "atan2(FLUX, ERR) > 1.5": "arctan2(FLUX, ERR) > 1.5",
    "sinh(ERR) > 0.5 AND cosh(ERR) < 1.5": "sinh(ERR) > 0.5 && cosh(ERR) < 1.5",
    "tanh(ERR) > 0.5": None,
    "floor(FLUX) == 20": None,
    "ceil(FLUX) == 20": None,
    "round(FLUX) == 20": None,
    "round(HALF) == 3": None,
    "round(HALF) == -2": None,
    "min(A, B) > 10": None,
    "max(A, B) < -10": None,
    "A BETWEEN B - 5 AND B + 5": "A >= B - 5 && A <= B + 5",
    "GOOD": None,
    "NOT GOOD": "!GOOD",
}


@pytest.fixture(scope="module")
def catalog(tmp_path_factory) -> str:
    rng = np.random.default_rng(20)
    path = str(tmp_path_factory.mktemp("formulas") / "catalog.fits")
    columns = {
        "ID": np.arange(N, dtype=np.int32),
        "FLAGS": rng.integers(0, 64, N).astype(np.int32),
        "A": rng.integers(-1000, 1000, N).astype(np.int32),
        "B": rng.integers(-1000, 1000, N).astype(np.int16),
        "K": rng.integers(-(2**40), 2**40, N),
        "RA": rng.uniform(149, 151, N),
        "DEC": rng.uniform(1, 3, N),
        "FLUX": rng.uniform(0.01, 50, N).astype(np.float32),
        "ERR": rng.uniform(0.01, 0.99, N),
        "HALF": rng.integers(-9, 9, N) / 2,
        "GOOD": rng.random(N) < 0.7,
    }
    with fitsio.FITS(path, "rw") as file:
        file.write(list(columns.values()), names=list(columns))
    return path


@pytest.mark.parametrize("where", CONDITIONS)
def test_the_rows_are_those_of_cfitsio(catalog, where) -> None:
    with fitsio.FITS(catalog) as file:
        expected = file[1].where(CONDITIONS[where] or where)
    assert 0 < len(expected) < N, "the condition says nothing"
    found = table.read(catalog, columns=["ID"], where=where)["ID"]
    assert np.array_equal(found.to_numpy(), expected)
    tensors = table.read_torch(catalog, columns=["ID"], where=where)["ID"]
    assert np.array_equal(tensors.numpy(), expected)
