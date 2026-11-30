import datetime as dt
import http.server
import io
import tempfile
import threading
import unittest
import urllib.parse
from pathlib import Path
from typing import Any, ClassVar
from xml.sax.saxutils import escape

import h5netcdf
import numpy as np
import xarray as xr
from metofficeaws_data.client import MetOfficeAwsClient
from metofficeaws_data.download import (
    GLOBAL_MODEL_PREFIX,
    UKV_MODEL_PREFIX,
    VARIABLES,
    build_key,
    download_global_partition,
    download_ukv_partition,
)
from metofficeaws_data.processing import (
    _read_raw_netcdf,
    _transform,
    _validate_and_preconvert_units,
    process_metoffice_aws_global_west_europe,
    process_metoffice_aws_ukv,
)
from metofficeaws_data.schema import MetOfficeAwsGlobalWestEuropeSchema, MetOfficeAwsUkvSchema
from schemas.validation import is_valid_netcdf_file

INIT_TIME = dt.datetime(2025, 1, 1, 6, 0, tzinfo=dt.UTC)

# Raw values (in source units) for each short variable in the synthetic source files
RAW_VALUES: dict[str, tuple[float, str]] = {
    "tcc": (0.37, "1"),
    "hcc": (0.2, "1"),
    "mcc": (0.3, "1"),
    "lcc": (0.4, "1"),
    "vis": (12000.0, "m"),
    "r2": (0.5, "1"),
    "prmsl": (101325.0, "Pa"),
    "prate": (1e-6, "m s-1"),
    "sdwe": (0.01, "m"),
    "dlwrf": (300.0, "W m-2"),
    "dswrf": (150.0, "W m-2"),
    "t2m": (288.15, "K"),
    "si10": (10.0, "m s-1"),
    "wdir": (270.0, "degrees"),
}


# --- synthetic source grids mirroring the real AWS files --- #


def _global_grid(wrap_0_360: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """A sub-region of the real Global 10km grid (cell centres, 0.09375 x 0.140625 degrees)."""
    lat = -89.953125 + np.arange(1920) * 0.09375
    lon = -179.9296875 + np.arange(2560) * 0.140625
    lat = lat[(lat > 30.0) & (lat < 68.0)]
    lon = lon[(lon > -20.0) & (lon < 30.0)]
    if wrap_0_360:
        lon = np.sort(lon % 360.0)
    return lat.astype(np.float32), lon.astype(np.float32)


def _ukv_grid() -> tuple[np.ndarray, np.ndarray]:
    """A sub-region of the real UKV 2km LAEA grid, ascending like the source files."""
    y = np.arange(-600000.0, 720001.0, 2000.0, dtype=np.float32)
    x = np.arange(-600000.0, 350001.0, 2000.0, dtype=np.float32)
    return y, x


def _make_source_file(
    short: str,
    step_hours: int,
    model: str,
    value: float | None = None,
    units: str | None = None,
    grid: tuple[np.ndarray, np.ndarray] | None = None,
    wrap_0_360: bool = False,
    init_time: dt.datetime = INIT_TIME,
) -> bytes:
    """Build an in-memory NetCDF4 file shaped like a real MetOffice AWS object."""
    nc_var = VARIABLES[short][1]
    raw_value, raw_units = RAW_VALUES[short]
    value = raw_value if value is None else value
    units = raw_units if units is None else units
    if model == GLOBAL_MODEL_PREFIX:
        y_name, x_name, gm_name = "latitude", "longitude", "latitude_longitude"
        y, x = grid if grid is not None else _global_grid(wrap_0_360)
    else:
        y_name, x_name, gm_name = (
            "projection_y_coordinate",
            "projection_x_coordinate",
            "lambert_azimuthal_equal_area",
        )
        y, x = grid if grid is not None else _ukv_grid()

    bio = io.BytesIO()
    with h5netcdf.File(bio, "w") as f:
        f.dimensions[y_name] = y.size
        f.dimensions[x_name] = x.size
        f.create_variable(y_name, (y_name,), data=y)
        f.create_variable(x_name, (x_name,), data=x)
        gm = f.create_variable(gm_name, (), dtype=np.int32)
        gm.attrs["grid_mapping_name"] = gm_name
        if model == UKV_MODEL_PREFIX:
            gm.attrs["latitude_of_projection_origin"] = 54.9
            gm.attrs["longitude_of_projection_origin"] = -2.5
            gm.attrs["false_easting"] = 0.0
            gm.attrs["false_northing"] = 0.0
        frt = f.create_variable(
            "forecast_reference_time", (), data=np.int64(int(init_time.timestamp()))
        )
        frt.attrs["units"] = "seconds since 1970-01-01 00:00:00"
        fp = f.create_variable("forecast_period", (), data=np.int32(step_hours * 3600))
        fp.attrs["units"] = "seconds"
        var = f.create_variable(
            nc_var,
            (y_name, x_name),
            data=np.full((y.size, x.size), value, dtype=np.float32),
            chunks=(128, 128),
            compression="gzip",
        )
        var.attrs["units"] = np.bytes_(units.encode())  # real files mix bytes/str attrs
        var.attrs["standard_name"] = nc_var
        var.attrs["grid_mapping"] = gm_name
        if short == "dswrf":
            var.attrs["cell_methods"] = "time: mean"
    return bio.getvalue()


class FakeAwsClient(MetOfficeAwsClient):
    """In-memory stand-in for the S3 bucket."""

    def __init__(self, objects: dict[str, bytes]) -> None:
        super().__init__()
        self.objects = objects

    def list_run_objects(self, prefix: str) -> set[str]:
        return {k for k in self.objects if k.startswith(prefix)}

    def fetch_bytes(self, key: str) -> bytes:
        if key not in self.objects:
            raise FileNotFoundError(key)
        return self.objects[key]


def _make_run(
    model: str,
    steps: range,
    overrides: dict[tuple[str, int], dict[str, Any]] | None = None,
    **kwargs: Any,
) -> dict[str, bytes]:
    objects: dict[str, bytes] = {}
    for step_hours in steps:
        for short, (slug, _) in VARIABLES.items():
            extra = (overrides or {}).get((short, step_hours), {})
            key = build_key(model, INIT_TIME, step_hours, slug)
            objects[key] = _make_source_file(short, step_hours, model, **{**kwargs, **extra})
    return objects


def _l0_like_dataset(
    values: dict[str, tuple[np.ndarray | float, str]],
    shape: tuple[int, int] = (2, 2),
) -> xr.Dataset:
    """Build an in-memory dataset shaped like a loaded L0 file (global grid)."""
    lat = np.array([55.0, 45.0][: shape[0]])
    lon = np.array([-5.0, 5.0][: shape[1]])
    data_vars = {}
    for short, (value, units) in values.items():
        arr = np.broadcast_to(np.asarray(value, dtype=np.float32), (1, *shape)).copy()
        data_vars[short] = (("step", "latitude", "longitude"), arr, {"units": units})
    ds = xr.Dataset(
        data_vars=data_vars,
        coords={
            "step": ("step", np.array([3], dtype=np.int64), {"units": "hours"}),
            "latitude": lat,
            "longitude": lon,
            "forecast_reference_time": np.datetime64("2025-01-01T06:00", "ns"),
        },
    )
    return ds


def _full_values(**overrides: tuple[np.ndarray | float, str]) -> dict:
    return {**{k: (v, u) for k, (v, u) in RAW_VALUES.items()}, **overrides}


class TestUnitConversions(unittest.TestCase):
    def _transform(self, **overrides: tuple[np.ndarray | float, str]) -> xr.Dataset:
        return _transform(
            _l0_like_dataset(_full_values(**overrides)),
            dims=MetOfficeAwsGlobalWestEuropeSchema.dims(),
        )

    def test_fractions_temperature_and_supersaturated_rh(self) -> None:
        out = self._transform(r2=(np.array([[1.966, 0.5], [0.0, 1.0]]), "1"))
        np.testing.assert_allclose(
            out["relative_humidity_2m"].values[0, 0], [[120.0, 50.0], [0.0, 100.0]], atol=1e-4
        )
        np.testing.assert_allclose(out["total_cloud_cover_atmosphere"].values, 37.0, atol=1e-4)
        np.testing.assert_allclose(out["temperature_2m"].values, 15.0, atol=1e-4)
        self.assertEqual(out["temperature_2m"].attrs["units"], "degC")
        self.assertEqual(out["relative_humidity_2m"].attrs["units"], "%")
        MetOfficeAwsGlobalWestEuropeSchema.validate(out)

    def test_rh_in_percent_is_not_rescaled(self) -> None:
        out = self._transform(r2=(85.0, "%"))
        np.testing.assert_allclose(out["relative_humidity_2m"].values, 85.0, atol=1e-4)

    def test_wind_speed_direction_quadrants_and_calm(self) -> None:
        speed = np.array([[10.0, 10.0], [0.0, 10.0]])
        direction = np.array([[0.0, 270.0], [np.nan, 90.0]])
        out = self._transform(si10=(speed, "m s-1"), wdir=(direction, "degrees"))
        u = out["wind_u_10m"].values[0, 0]
        v = out["wind_v_10m"].values[0, 0]
        # North wind (from 0 deg) blows southwards; west wind (from 270 deg) blows eastwards
        np.testing.assert_allclose(u, [[0.0, 10.0], [0.0, -10.0]], atol=1e-4)
        np.testing.assert_allclose(v, [[-10.0, 0.0], [0.0, 0.0]], atol=1e-4)
        self.assertFalse(np.isnan(u).any() or np.isnan(v).any())
        self.assertNotIn("wind_speed_10m", out.data_vars)

    def test_precipitation_and_pressure_conversions(self) -> None:
        out = self._transform(
            prate=(np.array([[1e-6, -1e-9], [0.0, 2e-6]]), "m s-1"), prmsl=(1013.25, "hPa")
        )
        np.testing.assert_allclose(
            out["total_precipitation_rate"].values[0, 0], [[1e-3, 0.0], [0.0, 2e-3]], rtol=1e-5
        )
        self.assertEqual(out["total_precipitation_rate"].attrs["units"], "kg m-2 s-1")
        np.testing.assert_allclose(
            out["pressure_reduced_to_mean_sea_level"].values, 101325.0, rtol=1e-6
        )

    def test_negative_visibility_snow_and_speed_are_clipped(self) -> None:
        ds = _l0_like_dataset(
            {
                "vis": (-5.0, "m"),
                "sdwe": (-0.1, "m"),
                "si10": (-1.0, "m s-1"),
                "wdir": (0.0, "degrees"),
            }
        )
        out = _validate_and_preconvert_units(ds)
        for key in ("vis", "sdwe", "si10"):
            self.assertEqual(float(out[key].min()), 0.0)
            self.assertIn("units", out[key].attrs)

    def test_snow_in_kg_m2_converted_to_metres(self) -> None:
        out = _validate_and_preconvert_units(_l0_like_dataset({"sdwe": (25.0, "kg m-2")}))
        np.testing.assert_allclose(out["sdwe"].values, 0.025, rtol=1e-6)
        self.assertEqual(out["sdwe"].attrs["units"], "m")

    def test_unknown_or_missing_units_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "unexpected units"):
            _validate_and_preconvert_units(_l0_like_dataset({"t2m": (15.0, "degC")}))
        with self.assertRaisesRegex(ValueError, "unexpected units"):
            _validate_and_preconvert_units(_l0_like_dataset({"prate": (1.0, "mm h-1")}))
        ds = _l0_like_dataset({"vis": (100.0, "m")})
        del ds["vis"].attrs["units"]
        with self.assertRaisesRegex(ValueError, "no `units`"):
            _validate_and_preconvert_units(ds)

    def test_transform_sorts_wraps_and_crops_longitude(self) -> None:
        ds = _l0_like_dataset(_full_values()).assign_coords(
            latitude=[45.0, 55.0], longitude=[350.0, 10.0]
        )
        out = _transform(ds, MetOfficeAwsGlobalWestEuropeSchema.dims(), (63, -12, 35, 26))
        np.testing.assert_allclose(out.latitude.values, [55.0, 45.0])
        np.testing.assert_allclose(out.longitude.values, [-10.0, 10.0])
        self.assertEqual(out.step.values.dtype, np.dtype("timedelta64[ns]"))
        self.assertEqual(out.step.values[0], np.timedelta64(3, "h"))
        self.assertEqual(out.init_time.values[0], np.datetime64("2025-01-01T06:00", "ns"))
        self.assertEqual(
            out["downward_short_wave_radiation_flux_surface"].dtype, np.dtype("float32")
        )


class TestDownloadAndProcess(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_global_end_to_end_crop_299_by_270(self) -> None:
        steps = range(3)
        client = FakeAwsClient(_make_run(GLOBAL_MODEL_PREFIX, steps))
        out_path = self.tmp / "global.nc"
        n = download_global_partition(client, INIT_TIME, out_path, steps=steps, max_workers=4)
        self.assertEqual(n, 14 * 3)
        self.assertTrue(is_valid_netcdf_file(out_path))
        with h5netcdf.File(out_path, "r") as f:
            self.assertEqual(int(f.attrs["ocf_complete"]), 1)
            self.assertEqual(dict(f.variables["dswrf"].attrs)["cell_methods"], "time: mean")
            self.assertEqual(f.variables["t2m"].attrs["units"], "K")

        out = process_metoffice_aws_global_west_europe(out_path)
        self.assertEqual(
            dict(out.sizes), {"init_time": 1, "step": 3, "latitude": 299, "longitude": 270}
        )
        self.assertAlmostEqual(float(out.latitude[0]), 62.953125)
        self.assertAlmostEqual(float(out.latitude[-1]), 35.015625)
        self.assertAlmostEqual(float(out.longitude[0]), -11.8828125)
        self.assertAlmostEqual(float(out.longitude[-1]), 25.9453125)
        self.assertEqual(out.init_time.values[0], np.datetime64("2025-01-01T06:00", "ns"))
        np.testing.assert_allclose(out["temperature_2m"].values, 15.0, atol=1e-4)
        np.testing.assert_allclose(out["relative_humidity_2m"].values, 50.0, atol=1e-4)
        np.testing.assert_allclose(out["total_cloud_cover_atmosphere"].values, 37.0, atol=1e-4)
        np.testing.assert_allclose(out["wind_u_10m"].values, 10.0, atol=1e-4)
        np.testing.assert_allclose(out["wind_v_10m"].values, 0.0, atol=1e-4)
        np.testing.assert_allclose(out["total_precipitation_rate"].values, 1e-3, rtol=1e-5)
        self.assertEqual(
            out["downward_short_wave_radiation_flux_surface"].attrs.get("cell_methods"),
            "time: mean",
        )

    def test_global_source_on_0_360_longitudes_gives_same_crop(self) -> None:
        steps = range(1)
        client = FakeAwsClient(_make_run(GLOBAL_MODEL_PREFIX, steps, wrap_0_360=True))
        out_path = self.tmp / "global_wrapped.nc"
        download_global_partition(client, INIT_TIME, out_path, steps=steps)
        out = process_metoffice_aws_global_west_europe(out_path)
        self.assertEqual(out.sizes["latitude"], 299)
        self.assertEqual(out.sizes["longitude"], 270)
        self.assertTrue(bool((np.diff(out.longitude.values) > 0).all()))
        self.assertAlmostEqual(float(out.longitude[0]), -11.8828125)

    def test_global_custom_bbox_nwse_validates(self) -> None:
        steps = range(1)
        bbox = (65.0, -15.0, 34.0, 28.0)
        client = FakeAwsClient(_make_run(GLOBAL_MODEL_PREFIX, steps))
        out_path = self.tmp / "global_wider.nc"
        download_global_partition(client, INIT_TIME, out_path, bbox_nwse=bbox, steps=steps)
        out = process_metoffice_aws_global_west_europe(out_path, bbox_nwse=bbox)
        self.assertGreater(float(out.latitude.max()), 63.0)
        self.assertLess(float(out.longitude.min()), -12.0)

    def test_ukv_end_to_end_laea_crop_639_by_455(self) -> None:
        steps = range(2)
        client = FakeAwsClient(_make_run(UKV_MODEL_PREFIX, steps))
        out_path = self.tmp / "ukv.nc"
        download_ukv_partition(client, INIT_TIME, out_path, steps=steps)
        self.assertTrue(is_valid_netcdf_file(out_path))
        out = process_metoffice_aws_ukv(out_path)
        MetOfficeAwsUkvSchema.validate(out)
        self.assertEqual(dict(out.sizes), {"init_time": 1, "step": 2, "y_laea": 639, "x_laea": 455})
        self.assertEqual(float(out.y_laea[0]), 700000.0)
        self.assertEqual(float(out.y_laea[-1]), -576000.0)
        self.assertEqual(float(out.x_laea[0]), -576000.0)
        self.assertEqual(float(out.x_laea[-1]), 332000.0)
        self.assertEqual(out.y_laea.dtype, np.dtype("float64"))

    def test_ukv_wrong_projection_rejected(self) -> None:
        steps = range(1)
        objects = _make_run(UKV_MODEL_PREFIX, steps)
        bad_key = build_key(UKV_MODEL_PREFIX, INIT_TIME, 0, VARIABLES["t2m"][0])
        bio = io.BytesIO(objects[bad_key])
        with h5netcdf.File(bio, "a") as f:
            f.variables["lambert_azimuthal_equal_area"].attrs["latitude_of_projection_origin"] = (
                50.0
            )
        objects[bad_key] = bio.getvalue()
        out_path = self.tmp / "ukv_bad.nc"
        with self.assertRaisesRegex(RuntimeError, "latitude_of_projection_origin"):
            download_ukv_partition(FakeAwsClient(objects), INIT_TIME, out_path, steps=steps)
        self.assertFalse(out_path.exists())

    def test_missing_keys_and_empty_listing_rejected(self) -> None:
        objects = _make_run(GLOBAL_MODEL_PREFIX, range(1))
        out_path = self.tmp / "missing.nc"
        # Default steps=range(55) requires 14 * 55 = 770 keys; only 14 exist
        with self.assertRaisesRegex(FileNotFoundError, "756 of 770"):
            download_global_partition(FakeAwsClient(objects), INIT_TIME, out_path)
        dropped = build_key(GLOBAL_MODEL_PREFIX, INIT_TIME, 0, VARIABLES["wdir"][0])
        del objects[dropped]
        with self.assertRaisesRegex(FileNotFoundError, "wind_direction_at_10m"):
            download_global_partition(FakeAwsClient(objects), INIT_TIME, out_path, steps=range(1))
        with self.assertRaises(FileNotFoundError):
            download_global_partition(FakeAwsClient({}), INIT_TIME, out_path, steps=range(1))
        self.assertFalse(out_path.exists())

    def test_inconsistent_grid_across_files_rejected(self) -> None:
        lat, lon = _global_grid()
        # Drop one latitude inside the crop window so the cropped grid shrinks to 298 rows
        overrides = {("vis", 1): {"grid": (np.delete(lat, lat.size // 2), lon)}}
        objects = _make_run(GLOBAL_MODEL_PREFIX, range(2), overrides=overrides)
        out_path = self.tmp / "inconsistent.nc"
        with self.assertRaisesRegex(RuntimeError, "cropped grid differs"):
            download_global_partition(
                FakeAwsClient(objects), INIT_TIME, out_path, steps=range(2), max_workers=2
            )
        self.assertFalse(out_path.exists())

    def test_wrong_forecast_reference_time_rejected(self) -> None:
        overrides = {("t2m", 0): {"init_time": INIT_TIME - dt.timedelta(hours=6)}}
        objects = _make_run(GLOBAL_MODEL_PREFIX, range(1), overrides=overrides)
        with self.assertRaisesRegex(RuntimeError, "forecast_reference_time"):
            download_global_partition(
                FakeAwsClient(objects), INIT_TIME, self.tmp / "frt.nc", steps=range(1)
            )

    def test_download_skips_when_valid_l0_file_already_exists(self) -> None:
        client = FakeAwsClient(_make_run(GLOBAL_MODEL_PREFIX, range(1)))
        out_path = self.tmp / "cached.nc"
        self.assertEqual(download_global_partition(client, INIT_TIME, out_path, steps=range(1)), 14)
        empty_client = FakeAwsClient({})
        self.assertEqual(
            download_global_partition(empty_client, INIT_TIME, out_path, steps=range(1)), 1
        )

    def test_incomplete_l0_rejected(self) -> None:
        client = FakeAwsClient(_make_run(GLOBAL_MODEL_PREFIX, range(1)))
        out_path = self.tmp / "incomplete.nc"
        download_global_partition(client, INIT_TIME, out_path, steps=range(1))
        self.assertTrue(is_valid_netcdf_file(out_path))
        with h5netcdf.File(out_path, "a") as f:
            del f.attrs["ocf_complete"]
        self.assertFalse(is_valid_netcdf_file(out_path))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            _read_raw_netcdf(out_path)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            process_metoffice_aws_global_west_europe(out_path)

    def test_is_valid_netcdf_file_rejects_non_hdf5_and_small_files(self) -> None:
        grib_like = self.tmp / "fake.nc"
        grib_like.write_bytes(b"GRIB" + b"\x00" * 20_000)
        self.assertFalse(is_valid_netcdf_file(grib_like))
        truncated = self.tmp / "truncated.nc"
        truncated.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\x00" * 20_000)
        self.assertFalse(is_valid_netcdf_file(truncated))
        self.assertFalse(is_valid_netcdf_file(self.tmp / "does_not_exist.nc"))


# --- real HTTP client against a local S3-like server --- #


class _FakeS3Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    objects: ClassVar[dict[str, bytes]] = {}
    page_size: ClassVar[int] = 2
    fail_first: ClassVar[set[str]] = set()
    log: ClassVar[list[tuple[str, str]]] = []

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        key = urllib.parse.unquote(parsed.path.lstrip("/"))
        self.log.append((self.command, key))
        if self.path in self.fail_first:
            self.fail_first.discard(self.path)
            self._send(503, b"slow down")
            return
        if not key:
            self._list(urllib.parse.parse_qs(parsed.query))
            return
        if key not in self.objects:
            self._send(404, b"not found")
            return
        self._send(200, self.objects[key])

    def _list(self, query: dict[str, list[str]]) -> None:
        prefix = query.get("prefix", [""])[0]
        keys = sorted(k for k in self.objects if k.startswith(prefix))
        start = int(query.get("continuation-token", ["0"])[0])
        page = keys[start : start + self.page_size]
        truncated = start + self.page_size < len(keys)
        contents = "".join(
            f"<Contents><Key>{escape(k)}</Key><Size>{len(self.objects[k])}</Size></Contents>"
            for k in page
        )
        token = (
            f"<NextContinuationToken>{start + self.page_size}</NextContinuationToken>"
            if truncated
            else ""
        )
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
            f"<Prefix>{escape(prefix)}</Prefix><KeyCount>{len(page)}</KeyCount>"
            f"<IsTruncated>{'true' if truncated else 'false'}</IsTruncated>{token}{contents}"
            "</ListBucketResult>"
        )
        self._send(200, xml.encode())


class TestMetOfficeAwsClient(unittest.TestCase):
    server: ClassVar[http.server.ThreadingHTTPServer]
    thread: ClassVar[threading.Thread]

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeS3Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self) -> None:
        _FakeS3Handler.objects = {}
        _FakeS3Handler.log = []
        _FakeS3Handler.fail_first = set()
        _FakeS3Handler.page_size = 2
        host, port = self.server.server_address[:2]
        self.client = MetOfficeAwsClient(
            bucket_url=f"http://{host}:{port}", backoff_seconds=0.01, max_retries=3
        )

    def tearDown(self) -> None:
        self.client.close()

    def test_list_run_objects_follows_pagination(self) -> None:
        _FakeS3Handler.objects = {f"run/a{i}.nc": b"x" * (i + 1) for i in range(5)}
        _FakeS3Handler.objects["other/b.nc"] = b"y"
        listing = self.client.list_run_objects("run/")
        self.assertEqual(listing, {f"run/a{i}.nc" for i in range(5)})
        list_calls = [entry for entry in _FakeS3Handler.log if entry[1] == ""]
        self.assertEqual(len(list_calls), 3)

    def test_context_manager_closes_worker_sockets(self) -> None:
        import concurrent.futures

        _FakeS3Handler.objects = {"run/a.nc": b"1", "run/b.nc": b"2"}
        host, port = self.server.server_address[:2]
        with MetOfficeAwsClient(f"http://{host}:{port}") as client:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                self.assertEqual(
                    list(ex.map(client.fetch_bytes, ["run/a.nc", "run/b.nc"])), [b"1", b"2"]
                )
            self.assertEqual(len(client._conns), 2)
        self.assertEqual(len(client._conns), 0)

    def test_fetch_bytes_retries_on_503_and_raises_on_404(self) -> None:
        _FakeS3Handler.objects = {"run/file.nc": b"payload"}
        _FakeS3Handler.fail_first = {"/run/file.nc"}
        self.assertEqual(self.client.fetch_bytes("run/file.nc"), b"payload")
        self.assertEqual(
            [e[0] for e in _FakeS3Handler.log if e[1] == "run/file.nc"], ["GET", "GET"]
        )
        with self.assertRaises(FileNotFoundError):
            self.client.fetch_bytes("run/missing.nc")


if __name__ == "__main__":
    unittest.main()
