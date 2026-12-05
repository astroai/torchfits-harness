"""Behaviour for the public symbols torchfits 1.4.0 adds.

``tests/test_public_surface.py`` requires every public symbol to appear in a
test; these make the 1.4.0 additions (docs/work/release-notes-1.4.0.md in
torchfits) do their documented work, through the public API: the typed
errors and their message builders, ``Progress``, the cache policy and its
errors, ``update_header``, the loader helpers, multi-band datasets, random
groups, the streaming image writer and the batched augmentations.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch
from astropy.io import fits

import torchfits
from torchfits_harness import subject_at_least

pytestmark = pytest.mark.skipif(
    not subject_at_least("1.4.0"),
    reason="symbols torchfits 1.4.0 adds; the subject predates them",
)


def _image(path, data=None, **cards) -> str:
    hdu = fits.PrimaryHDU(
        np.arange(16, dtype=np.float32).reshape(4, 4) if data is None else data
    )
    for key, value in cards.items():
        hdu.header[key] = value
    hdu.writeto(str(path), overwrite=True)
    return str(path)


# --------------------------------------------------------------------------
# Typed errors
# --------------------------------------------------------------------------


def test_fits_format_error_for_a_non_fits_file(tmp_path) -> None:
    path = tmp_path / "notes.fits"
    path.write_text("this is not FITS\n" * 200)
    with pytest.raises(torchfits.FITSFormatError) as excinfo:
        torchfits.read(str(path))
    err = excinfo.value
    assert isinstance(err, OSError) and isinstance(err, RuntimeError)
    assert err.path == str(path)
    assert str(path) in str(err)

    built = torchfits.FITSFormatError.for_path(path, "is empty")
    assert str(built) == f"{path} is empty" and built.path == str(path)
    truncated = torchfits.TruncatedFITSError.for_path(path, "ends early")
    assert isinstance(truncated, torchfits.FITSFormatError)


def test_hdu_type_error_for_a_table_call_on_an_image(tmp_path) -> None:
    path = _image(tmp_path / "img.fits")
    with pytest.raises(torchfits.HDUTypeError) as excinfo:
        torchfits.table.read(path, hdu=0)
    err = excinfo.value
    assert isinstance(err, TypeError) and isinstance(err, RuntimeError)
    assert err.hdu == 0

    built = torchfits.HDUTypeError.for_hdu(
        path, 1, "IMAGE", "BINTABLE", hint="use torchfits.read"
    )
    assert (built.path, built.hdu, built.actual, built.expected) == (
        path,
        1,
        "IMAGE",
        "BINTABLE",
    )
    assert str(built).startswith("HDU 1 of ") and str(built).endswith(
        "; use torchfits.read"
    )


def test_keyword_not_found_error_suggests_the_near_miss(tmp_path) -> None:
    path = _image(tmp_path / "img.fits", OBJECT="M31")
    with pytest.raises(torchfits.KeywordNotFoundError) as excinfo:
        torchfits.read_keys(path, ["OBJEKT"], hdu=0)
    err = excinfo.value
    assert isinstance(err, KeyError) and isinstance(err, RuntimeError)
    assert err.keywords == ("OBJEKT",)
    assert "did you mean 'OBJECT'" in str(err)

    with pytest.raises(KeyError):
        torchfits.read_header(path, 0)["NOPE"]

    built = torchfits.KeywordNotFoundError.for_keys(["EXPTIM"], ["EXPTIME", "DATE"])
    assert built.keywords == ("EXPTIM",)
    assert "did you mean 'EXPTIME'" in str(built)


def test_column_error_builders_name_the_columns(tmp_path) -> None:
    unknown = torchfits.UnknownColumnError.for_names(
        ["FLUXX"], ["FLUX", "RA"], path="cat.fits", hdu=1
    )
    assert isinstance(unknown, KeyError) and isinstance(unknown, ValueError)
    assert unknown.columns == ("FLUXX",) and unknown.hdu == 1
    assert "did you mean 'FLUX'" in str(unknown)

    exists = torchfits.ColumnExistsError.for_names(["RA"], path="cat.fits", hdu=1)
    assert exists.columns == ("RA",)
    assert "already exists" in str(exists)

    path = str(tmp_path / "cat.fits")
    torchfits.table.write(path, {"RA": np.arange(3.0)})
    with pytest.raises(torchfits.ColumnExistsError):
        torchfits.table.insert_column(path, "RA", np.zeros(3), hdu=1)


# --------------------------------------------------------------------------
# Progress and update_header
# --------------------------------------------------------------------------


def test_progress_events_and_cancellation(tmp_path) -> None:
    pa = pytest.importorskip("pyarrow")

    def batches():
        for start in range(0, 30, 10):
            yield pa.record_batch({"X": pa.array(np.arange(start, start + 10))})

    events: list[torchfits.Progress] = []
    path = tmp_path / "streamed.fits"
    torchfits.table.write(str(path), batches(), progress=events.append)
    assert [e.done for e in events][-1] == 30
    assert all(e.unit == "rows" and e.path == str(path) for e in events)
    assert [e.done for e in events] == sorted(e.done for e in events)

    def cancel(event: torchfits.Progress) -> None:
        if event.done >= 10:
            raise KeyboardInterrupt

    cancelled = tmp_path / "cancelled.fits"
    with pytest.raises(KeyboardInterrupt):
        torchfits.table.write(str(cancelled), batches(), progress=cancel)
    assert not cancelled.exists()
    assert sorted(os.listdir(tmp_path)) == ["streamed.fits"]


def test_update_header_edits_in_place_and_validates_first(tmp_path) -> None:
    path = _image(tmp_path / "img.fits", OBSERVER="me", OLDKEY=1)
    torchfits.update_header(
        path,
        {"OBJECT": ("NGC 1234", "target"), "EXPTIME": 30.0},
        hdu=0,
        delete="OBSERVER",
        rename={"OLDKEY": "NEWKEY"},
        history="edited by the harness",
    )
    header = torchfits.read_header(path, 0)
    assert header["OBJECT"] == "NGC 1234"
    assert header.card("OBJECT").comment == "target"
    assert header["EXPTIME"] == 30.0
    assert header["NEWKEY"] == 1 and "OLDKEY" not in header
    assert "OBSERVER" not in header
    with fits.open(path) as hdul:
        assert "edited by the harness" in str(hdul[0].header["HISTORY"])
        np.testing.assert_array_equal(
            hdul[0].data, np.arange(16, dtype=np.float32).reshape(4, 4)
        )

    before = open(path, "rb").read()
    with pytest.raises(ValueError):
        torchfits.update_header(path, {"NAXIS1": 5})
    with pytest.raises(torchfits.KeywordNotFoundError):
        torchfits.update_header(path, {"OBJECT": "other"}, delete="NOPE")
    assert open(path, "rb").read() == before


# --------------------------------------------------------------------------
# Cache policy and cache errors
# --------------------------------------------------------------------------


def test_set_cache_policy_sets_the_environment(monkeypatch) -> None:
    from torchfits import cache

    for name in (
        "TORCHFITS_CACHE_MAX_BYTES",
        "TORCHFITS_OFFLINE",
        "TORCHFITS_CACHE_VERIFY",
    ):
        monkeypatch.setenv(name, "")  # restored at teardown
        monkeypatch.delenv(name)
    cache.set_cache_policy(max_bytes="2G", offline=True, verify=False)
    assert os.environ["TORCHFITS_CACHE_MAX_BYTES"] in ("2G", str(2 * 1024**3))
    assert os.environ["TORCHFITS_OFFLINE"] not in ("", "0")
    assert os.environ.get("TORCHFITS_CACHE_VERIFY") in ("0", "false", "off", "no")
    cache.set_cache_policy(max_bytes=None, offline=None, verify=None)
    assert not os.environ.get("TORCHFITS_CACHE_MAX_BYTES")
    assert os.environ.get("TORCHFITS_OFFLINE", "") in ("", "0")
    assert issubclass(cache.CacheFullError, OSError)


def test_offline_miss_raises_offline_error_without_a_request(
    tmp_path, fits_http
) -> None:
    from torchfits import cache
    from torchfits.data.remote import resolve_local_path

    server = fits_http({"/a.fits": open(_image(tmp_path / "a.fits"), "rb").read()})
    cache.set_cache_policy(offline=True)
    try:
        with pytest.raises(cache.OfflineError):
            resolve_local_path(server.url("a.fits"), cache_dir=tmp_path / "cache")
    finally:
        cache.set_cache_policy(offline=None)
    assert server.gets() == []


def test_datasum_mismatch_raises_integrity_error(tmp_path, fits_http) -> None:
    from torchfits import cache
    from torchfits.data.remote import cache_path_for_url, resolve_local_path

    path = tmp_path / "summed.fits"
    hdu = fits.PrimaryHDU(np.arange(16, dtype=np.float32).reshape(4, 4))
    hdu.add_checksum()
    hdu.writeto(str(path))
    body = bytearray(path.read_bytes())
    body[2880 + 5] ^= 0xFF  # one data byte: DATASUM no longer matches
    server = fits_http({"/summed.fits": bytes(body)})
    url = server.url("summed.fits")
    with pytest.raises(cache.IntegrityError):
        resolve_local_path(url, cache_dir=tmp_path / "cache")
    assert not cache_path_for_url(url, cache_dir=tmp_path / "cache").exists()


# --------------------------------------------------------------------------
# Loader helpers
# --------------------------------------------------------------------------


def test_device_prefetcher_on_cpu_applies_the_transform() -> None:
    """On the CPU batches pass through and ``transform`` still applies; a
    ``(payload, label)`` batch hands the transform its payload only."""
    from torchfits.data import DevicePrefetcher

    host = [torch.arange(4.0), torch.arange(4.0, 8.0)]
    batches = DevicePrefetcher(host, "cpu", transform=lambda b: b * 2)
    assert len(batches) == 2
    assert torch.equal(torch.cat(list(batches)), torch.arange(8.0) * 2)

    pairs = [(torch.ones(3), torch.tensor([1, 2, 3]))]
    ((payload, label),) = list(DevicePrefetcher(pairs, "cpu", transform=lambda b: -b))
    assert torch.equal(payload, -torch.ones(3))
    assert torch.equal(label, torch.tensor([1, 2, 3]))


def test_shape_bucket_batch_sampler_keeps_one_key_per_batch() -> None:
    from torchfits.data import ShapeBucketBatchSampler

    keys = [(32, 32), (64, 64)] * 10
    sampler = ShapeBucketBatchSampler(keys, batch_size=3, shuffle=True, seed=7)
    batches = list(sampler)
    assert sorted(i for b in batches for i in b) == list(range(20))
    assert all(len({keys[i] for i in b}) == 1 for b in batches)
    assert len(batches) == len(sampler)

    sampler.set_epoch(3)
    first = list(sampler)
    sampler.set_epoch(3)
    assert list(sampler) == first


def test_multiband_dataset_by_extver_and_by_file(tmp_path) -> None:
    from torchfits.data import Band, Ext, FitsMultiBandDataset

    mef = tmp_path / "flt.fits"
    hdus = [fits.PrimaryHDU()]
    for ver in (1, 2):
        sci = fits.ImageHDU(np.full((4, 5), ver, dtype=np.float32), name="SCI")
        err = fits.ImageHDU(np.full((4, 5), 0.5, dtype=np.float32), name="ERR")
        for h in (sci, err):
            h.header["EXTVER"] = ver
        hdus += [sci, err]
    fits.HDUList(hdus).writeto(str(mef))
    chips = [Band(f"chip{v}", sci=("SCI", v), sigma=("ERR", v)) for v in (1, 2)]
    ds = FitsMultiBandDataset([str(mef)], chips)
    assert ds.band_names == ["chip1", "chip2"] or tuple(ds.band_names) == (
        "chip1",
        "chip2",
    )
    item = ds[0]
    assert item["flux"].shape == (2, 4, 5)
    assert torch.equal(item["flux"][1], torch.full((4, 5), 2.0))
    torch.testing.assert_close(item["ivar"], torch.full((2, 4, 5), 4.0))

    image = _image(tmp_path / "image-g.fits", np.ones((3, 3), dtype=np.float32))
    invvar = _image(tmp_path / "invvar-g.fits", np.full((3, 3), 9, dtype=np.float32))
    g = Band("g", sci=Ext(0, file="image-g"), ivar=Ext(0, file="invvar-g"))
    legacy = FitsMultiBandDataset([{"image-g": image, "invvar-g": invvar}], [g])
    sample = legacy[0]
    assert sample["flux"].shape == (1, 3, 3)
    assert torch.equal(sample["ivar"], torch.full((1, 3, 3), 9.0))


# --------------------------------------------------------------------------
# Random groups and the streaming image writer
# --------------------------------------------------------------------------


def test_random_groups_params_sum_repeated_names(tmp_path) -> None:
    from torchfits.hdu import RandomGroups

    gcount = 3
    data = np.arange(gcount * 2 * 4, dtype=np.float32).reshape(gcount, 1, 2, 4)
    pardata = [
        np.array([1.0, 2.0, 3.0]),
        np.array([10.0, 20.0, 30.0]),
        np.array([2450000.0] * 3),
        np.array([0.25, 0.5, 0.75]),
    ]
    groups = fits.GroupData(
        data, parnames=["UU", "VV", "DATE", "DATE"], pardata=pardata, bitpix=-32
    )
    path = tmp_path / "uv.fits"
    fits.GroupsHDU(groups).writeto(str(path))

    out = torchfits.read(str(path), hdu=0)
    assert isinstance(out, RandomGroups)
    assert len(out) == gcount
    assert set(out.params) == {"UU", "VV", "DATE"}
    torch.testing.assert_close(
        out.params["DATE"].double(),
        torch.tensor([2450000.25, 2450000.5, 2450000.75], dtype=torch.float64),
    )
    torch.testing.assert_close(
        out.params["UU"].double(), torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    )


def test_image_writer_reports_rows_and_tile_rows(tmp_path) -> None:
    from torchfits.image import ImageWriter

    full = torch.arange(64 * 16, dtype=torch.float32).reshape(64, 16)
    path = tmp_path / "bands.fits"
    with torchfits.image.writer(str(path), (64, 16), torch.float32) as w:
        assert isinstance(w, ImageWriter)
        for y in range(0, 64, 16):
            w.write(full[y : y + 16])
            assert w.rows_written == y + 16
    assert torch.equal(torchfits.read(str(path)), full)

    packed = tmp_path / "bands.fits.fz"
    with torchfits.image.writer(
        str(packed), (64, 16), torch.float32, compress="GZIP_1"
    ) as w:
        assert w.compressed
        step = w.tile_rows
        assert step >= 1
        for y in range(0, 64, step):
            w.write(full[y : y + step])
    assert torch.equal(torchfits.read(str(packed), hdu=1), full)


# --------------------------------------------------------------------------
# Batched augmentations
# --------------------------------------------------------------------------


def _batch(b=4, c=2, h=8, w=8) -> torch.Tensor:
    return torch.arange(b * c * h * w, dtype=torch.float32).reshape(b, c, h, w)


def test_dihedral_augmentations_permute_pixels_and_invert() -> None:
    from torchfits.transforms import RandomDihedral, RandomFlip, RandomRot90

    x = _batch()
    for aug in (
        RandomFlip(p=1.0, generator=0),
        RandomRot90(generator=1),
        RandomDihedral(generator=2),
    ):
        y = aug(x)
        assert y.shape == x.shape
        # A flip or turn only moves pixels: every sample keeps its values.
        assert torch.equal(
            y.flatten(1).sort(dim=1).values, x.flatten(1).sort(dim=1).values
        )
        assert torch.equal(aug.inverse(y), x)
    flipped = RandomFlip(p=1.0, axes=("x",), generator=0)(x)
    assert torch.equal(flipped, x.flip(-1))


def test_random_crop_and_cutout_carry_the_companions() -> None:
    from torchfits.transforms import RandomCrop, RandomCutout

    x = _batch()
    crop = RandomCrop(4, generator=0)(
        {
            "flux": x,
            "ivar": torch.ones_like(x),
            "mask": torch.ones_like(x, dtype=torch.bool),
        }
    )
    assert crop["flux"].shape == (4, 2, 4, 4)
    assert crop["ivar"].shape == crop["mask"].shape == (4, 2, 4, 4)

    out = RandomCutout(3, count=1, generator=0)(
        {"flux": x.clone(), "ivar": torch.ones_like(x)}
    )
    blanked = torch.isnan(out["flux"])
    assert blanked.flatten(1).sum(1).tolist() == [2 * 9] * 4  # 3x3, both bands
    assert torch.equal(out["mask"], ~blanked)
    assert torch.equal(out["ivar"] == 0, blanked)


def test_rebin_conserves_flux_and_adds_variances() -> None:
    from torchfits.transforms import Rebin

    x = _batch()
    out = Rebin(2)({"flux": x, "ivar": torch.full_like(x, 4.0)})
    assert out["flux"].shape == (4, 2, 4, 4)
    torch.testing.assert_close(out["flux"].sum(dim=(-2, -1)), x.sum(dim=(-2, -1)))
    # four variances of 1/4 add to 1: ivar 1.
    torch.testing.assert_close(out["ivar"], torch.ones(4, 2, 4, 4))


def test_ivar_noise_follows_the_inverse_variance() -> None:
    from torchfits.transforms import IvarNoise

    flux = torch.zeros(8, 1, 64, 64)
    ivar = torch.full_like(flux, 100.0)
    ivar[:, :, :, :32] = 0.0  # no information: left alone
    out = IvarNoise(1.0, generator=0)({"flux": flux, "ivar": ivar})
    noisy = out["flux"][..., 32:]
    assert torch.equal(out["flux"][..., :32], flux[..., :32])
    assert 0.08 < float(noisy.std()) < 0.12  # sigma = 1 / sqrt(100)
    # propagate_ivar: the variance doubled.
    torch.testing.assert_close(out["ivar"][..., 32:], torch.full_like(noisy, 50.0))


# --------------------------------------------------------------------------
# Common error base, remote errors and grouping tables
# --------------------------------------------------------------------------


def test_every_torchfits_error_is_a_torchfits_error(tmp_path) -> None:
    for cls in (
        torchfits.FITSFormatError,
        torchfits.HDUNotFoundError,
        torchfits.UnknownColumnError,
        torchfits.TransientFetchError,
        torchfits.SourceAuthError,
    ):
        assert issubclass(cls, torchfits.TorchFitsError)
    assert issubclass(torchfits.TransientFetchError, OSError)
    assert issubclass(torchfits.SourceAuthError, PermissionError)
    path = tmp_path / "notes.fits"
    path.write_text("this is not FITS\n" * 200)
    with pytest.raises(torchfits.TorchFitsError):
        torchfits.read(str(path))


def test_group_members_resolves_a_grouping_table(tmp_path) -> None:
    target = tmp_path / "member.fits"
    fits.HDUList(
        [fits.PrimaryHDU(), fits.ImageHDU(np.zeros((2, 2), np.float32), name="SCI")]
    ).writeto(str(target))
    grouping = fits.BinTableHDU.from_columns(
        [
            fits.Column("MEMBER_XTENSION", "8A", array=["IMAGE"]),
            fits.Column("MEMBER_NAME", "8A", array=["SCI"]),
            fits.Column("MEMBER_VERSION", "J", array=[1]),
            fits.Column("MEMBER_POSITION", "J", array=[2]),
            fits.Column("MEMBER_LOCATION", "64A", array=["member.fits"]),
            fits.Column("MEMBER_URI_TYPE", "3A", array=["URL"]),
        ],
        name="GROUPING",
    )
    gpath = tmp_path / "group.fits"
    fits.HDUList([fits.PrimaryHDU(), grouping]).writeto(str(gpath))
    members = torchfits.table.group_members(str(gpath))
    assert len(members) == 1
    member = members[0]
    assert isinstance(member, torchfits.table.GroupMember)
    assert os.path.samefile(member.path, target)
    assert member.hdu in (1, "SCI")
