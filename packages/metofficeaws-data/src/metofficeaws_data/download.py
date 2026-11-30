import concurrent.futures
import datetime as dt
import io
import logging
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5netcdf
import numpy as np
from schemas.validation import is_valid_netcdf_file

from .client import MetOfficeAwsClient

logger = logging.getLogger(__name__)

GLOBAL_MODEL_PREFIX = "global-deterministic-10km"
UKV_MODEL_PREFIX = "uk-deterministic-2km"

# Short variable key -> (file slug in the S3 key, NetCDF variable name inside the file).
# The short keys are the raw names understood by `schemas.um_grib.normalize_um_variables`.
VARIABLES: dict[str, tuple[str, str]] = {
    "tcc": ("cloud_amount_of_total_cloud", "cloud_area_fraction"),
    "hcc": ("cloud_amount_of_high_cloud", "high_type_cloud_area_fraction"),
    "mcc": ("cloud_amount_of_medium_cloud", "medium_type_cloud_area_fraction"),
    "lcc": ("cloud_amount_of_low_cloud", "low_type_cloud_area_fraction"),
    "vis": ("visibility_at_screen_level", "visibility_in_air"),
    "r2": ("relative_humidity_at_screen_level", "relative_humidity"),
    "prmsl": ("pressure_at_mean_sea_level", "air_pressure_at_sea_level"),
    "prate": ("precipitation_rate", "lwe_precipitation_rate"),
    "sdwe": ("snow_depth_water_equivalent", "lwe_thickness_of_surface_snow_amount"),
    "dlwrf": (
        "radiation_flux_in_longwave_downward_at_surface",
        "surface_downwelling_longwave_flux_in_air",
    ),
    "dswrf": (
        "radiation_flux_in_shortwave_total_downward_at_surface",
        "surface_downwelling_shortwave_flux_in_air",
    ),
    "t2m": ("temperature_at_screen_level", "air_temperature"),
    "si10": ("wind_speed_at_10m", "wind_speed"),
    "wdir": ("wind_direction_at_10m", "wind_from_direction"),
}

# Expected UKV Lambert Azimuthal Equal Area grid-mapping parameters
UKV_LAEA_PROJECTION: dict[str, float] = {
    "latitude_of_projection_origin": 54.9,
    "longitude_of_projection_origin": -2.5,
    "false_easting": 0.0,
    "false_northing": 0.0,
}

_PRESERVED_ATTRS = ("units", "standard_name", "long_name", "cell_methods")
_PRESERVED_ROOT_ATTRS = ("um_version", "mosg__grid_version", "mosg__model_configuration")
_COORD_TOLERANCE = 1e-3


@dataclass(frozen=True)
class _Task:
    step_index: int
    step_hours: int
    short_name: str
    nc_var: str
    key: str


@dataclass(frozen=True)
class _CroppedField:
    data: np.ndarray
    y: np.ndarray
    x: np.ndarray
    attrs: dict[str, str]
    root_attrs: dict[str, str]


@dataclass(frozen=True)
class _GridSpec:
    """Describes how to crop a source grid and name the output dimensions."""

    src_y: str
    src_x: str
    out_y: str
    out_x: str
    y_bounds: tuple[float, float]
    x_bounds: tuple[float, float]
    wrap_longitude: bool = False
    projection: Mapping[str, float] | None = None


def _as_utc(init_time: dt.datetime) -> dt.datetime:
    if init_time.tzinfo is None:
        return init_time.replace(tzinfo=dt.UTC)
    return init_time.astimezone(dt.UTC)


def _decode_attr(value: Any) -> Any:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray) and value.size == 1:
        return _decode_attr(value.item())
    return value


def build_key(model_prefix: str, init_time: dt.datetime, step_hours: int, file_slug: str) -> str:
    """Build the S3 object key for one model field at one forecast step."""
    init_time = _as_utc(init_time)
    valid_time = init_time + dt.timedelta(hours=step_hours)
    return (
        f"{model_prefix}/{init_time:%Y%m%dT%H%MZ}/"
        f"{valid_time:%Y%m%dT%H%MZ}-PT{step_hours:04d}H00M-{file_slug}.nc"
    )


def _segments(sorted_idx: np.ndarray) -> list[tuple[int, int]]:
    """Split sorted indices into contiguous `[start, stop)` runs."""
    breaks = np.flatnonzero(np.diff(sorted_idx) != 1) + 1
    return [(int(run[0]), int(run[-1]) + 1) for run in np.split(sorted_idx, breaks)]


def _read_crop(var: Any, y_idx: np.ndarray, x_idx: np.ndarray) -> np.ndarray:
    """Read only the hyperslabs covering `y_idx` x `x_idx`, returned in the requested order."""
    ys = np.sort(y_idx)
    xs = np.sort(x_idx)
    blocks = [[np.asarray(var[a:b, c:d]) for c, d in _segments(xs)] for a, b in _segments(ys)]
    sub = np.block(blocks)
    return sub[np.ix_(np.searchsorted(ys, y_idx), np.searchsorted(xs, x_idx))]


def _select_indices(values: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
    """Indices of `values` within inclusive `bounds`, ordered by ascending coordinate value."""
    lo, hi = min(bounds), max(bounds)
    idx = np.flatnonzero((values >= lo - _COORD_TOLERANCE) & (values <= hi + _COORD_TOLERANCE))
    return idx[np.argsort(values[idx], kind="stable")]


def _check_run_metadata(f: h5netcdf.File, task: _Task, init_time: dt.datetime) -> None:
    """Verify the file's `forecast_reference_time` / `forecast_period` match the requested key."""
    if "forecast_reference_time" in f.variables:
        frt = f.variables["forecast_reference_time"]
        units = str(_decode_attr(frt.attrs.get("units", "")))
        if units.startswith("seconds since 1970-01-01"):
            expected = int(init_time.timestamp())
            actual = int(np.asarray(frt[()]).item())
            if actual != expected:
                raise RuntimeError(
                    f"{task.key}: forecast_reference_time {actual} != expected {expected}"
                )
    if "forecast_period" in f.variables:
        fp = f.variables["forecast_period"]
        if str(_decode_attr(fp.attrs.get("units", ""))) == "seconds":
            actual = int(np.asarray(fp[()]).item())
            if actual != task.step_hours * 3600:
                raise RuntimeError(
                    f"{task.key}: forecast_period {actual}s != expected {task.step_hours * 3600}s"
                )


def _check_projection(
    f: h5netcdf.File, var: Any, task: _Task, expected: Mapping[str, float]
) -> None:
    grid_mapping = _decode_attr(var.attrs.get("grid_mapping"))
    if not grid_mapping or grid_mapping not in f.variables:
        return
    gm_attrs = f.variables[grid_mapping].attrs
    gm_name = _decode_attr(gm_attrs.get("grid_mapping_name", ""))
    if gm_name and gm_name != "lambert_azimuthal_equal_area":
        raise RuntimeError(f"{task.key}: unexpected grid mapping {gm_name!r}")
    for attr, value in expected.items():
        if attr in gm_attrs and not np.isclose(float(gm_attrs[attr]), value):
            raise RuntimeError(
                f"{task.key}: projection attribute {attr}={gm_attrs[attr]} != expected {value}"
            )


def _read_field(
    fileobj: io.IOBase,
    task: _Task,
    grid: _GridSpec,
    init_time: dt.datetime,
) -> _CroppedField:
    """Open one source NetCDF file and return its cropped 2D field."""
    with h5netcdf.File(fileobj, "r") as f:
        if task.nc_var not in f.variables:
            raise RuntimeError(
                f"{task.key}: variable {task.nc_var!r} not found (have {sorted(f.variables)})"
            )
        var = f.variables[task.nc_var]
        if tuple(var.dimensions) != (grid.src_y, grid.src_x):
            raise RuntimeError(
                f"{task.key}: unexpected dimensions {var.dimensions}, "
                f"expected {(grid.src_y, grid.src_x)}"
            )
        _check_run_metadata(f, task, init_time)
        if grid.projection is not None:
            _check_projection(f, var, task, grid.projection)

        y = np.asarray(f.variables[grid.src_y][:], dtype=np.float64)
        x = np.asarray(f.variables[grid.src_x][:], dtype=np.float64)
        if grid.wrap_longitude and float(x.max()) > 180:
            x = ((x + 180.0) % 360.0) - 180.0
        y_idx = _select_indices(y, grid.y_bounds)
        x_idx = _select_indices(x, grid.x_bounds)
        if y_idx.size == 0 or x_idx.size == 0:
            raise RuntimeError(
                f"{task.key}: empty crop for {grid.src_y}={grid.y_bounds}, "
                f"{grid.src_x}={grid.x_bounds}"
            )

        data = _read_crop(var, y_idx, x_idx).astype(np.float32)
        raw_attrs = {k: _decode_attr(v) for k, v in var.attrs.items()}
        for fill_attr in ("_FillValue", "missing_value"):
            fill = raw_attrs.get(fill_attr)
            if fill is not None:
                data[data == np.float32(fill)] = np.nan
        scale = raw_attrs.get("scale_factor")
        offset = raw_attrs.get("add_offset")
        if scale is not None:
            data = data * np.float32(scale)
        if offset is not None:
            data = data + np.float32(offset)

        attrs = {k: str(raw_attrs[k]) for k in _PRESERVED_ATTRS if raw_attrs.get(k) is not None}
        root_attrs = {
            k: str(_decode_attr(f.attrs[k]))
            for k in _PRESERVED_ROOT_ATTRS
            if k in f.attrs and f.attrs[k] is not None
        }
        return _CroppedField(data=data, y=y[y_idx], x=x[x_idx], attrs=attrs, root_attrs=root_attrs)


def _make_worker(
    client: MetOfficeAwsClient,
    grid: _GridSpec,
    init_time: dt.datetime,
) -> Callable[[_Task], _CroppedField]:
    def _work(task: _Task) -> _CroppedField:
        with io.BytesIO(client.fetch_bytes(task.key)) as fileobj:
            return _read_field(fileobj, task, grid, init_time)

    return _work


def _build_tasks(
    client: MetOfficeAwsClient,
    model_prefix: str,
    init_time: dt.datetime,
    steps: Iterable[int],
) -> list[_Task]:
    """List the run on S3 and return one task per (step, variable), failing if any key is missing."""
    prefix = f"{model_prefix}/{init_time:%Y%m%dT%H%MZ}/"
    listing = client.list_run_objects(prefix)
    if not listing:
        raise FileNotFoundError(f"No objects found under s3 prefix {prefix!r}")

    tasks: list[_Task] = []
    missing: list[str] = []
    for step_index, step_hours in enumerate(steps):
        for short_name, (slug, nc_var) in VARIABLES.items():
            key = build_key(model_prefix, init_time, step_hours, slug)
            if key not in listing:
                missing.append(key)
                continue
            tasks.append(_Task(step_index, step_hours, short_name, nc_var, key))
    if missing:
        preview = "\n".join(missing[:20])
        more = f"\n... and {len(missing) - 20} more" if len(missing) > 20 else ""
        raise FileNotFoundError(
            f"Run {prefix!r} is incomplete: {len(missing)} of "
            f"{len(missing) + len(tasks)} required files missing:\n{preview}{more}"
        )
    return tasks


def _init_output(
    f: h5netcdf.File,
    first: _CroppedField,
    grid: _GridSpec,
    steps: Sequence[int],
    init_time: dt.datetime,
    model_prefix: str,
) -> None:
    ny, nx = first.data.shape
    f.dimensions["step"] = len(steps)
    f.dimensions[grid.out_y] = ny
    f.dimensions[grid.out_x] = nx

    step_var = f.create_variable("step", ("step",), data=np.asarray(steps, dtype=np.int64))
    step_var.attrs["units"] = "hours"
    step_var.attrs["standard_name"] = "forecast_period"
    f.create_variable(grid.out_y, (grid.out_y,), data=first.y.astype(np.float64))
    f.create_variable(grid.out_x, (grid.out_x,), data=first.x.astype(np.float64))
    frt = f.create_variable(
        "forecast_reference_time", (), data=np.int64(int(init_time.timestamp()))
    )
    frt.attrs["units"] = "seconds since 1970-01-01 00:00:00"
    frt.attrs["standard_name"] = "forecast_reference_time"
    frt.attrs["calendar"] = "standard"

    for short_name in VARIABLES:
        f.create_variable(
            short_name,
            ("step", grid.out_y, grid.out_x),
            dtype=np.float32,
            chunks=(1, ny, nx),
            compression="gzip",
            compression_opts=1,
            shuffle=True,
            fillvalue=np.float32(np.nan),
        )

    f.attrs["init_time"] = init_time.strftime("%Y-%m-%dT%H:%M:%SZ")
    f.attrs["source"] = f"Met Office AWS Open Data: {model_prefix}"
    for attr, value in first.root_attrs.items():
        f.attrs[attr] = value


def _download_partition(
    client: MetOfficeAwsClient,
    init_time: dt.datetime,
    out_path: Path,
    model_prefix: str,
    grid: _GridSpec,
    steps: Iterable[int],
    max_workers: int,
) -> int:
    """Download, crop, and write every (step, variable) field of a run into one NetCDF4 file.

    Fields are fetched in parallel through a bounded window and written slice-by-slice in
    step-major order. The root attribute `ocf_complete=1` is stamped only after every slice has
    been written; on any failure `out_path` is removed.
    """
    if is_valid_netcdf_file(out_path):
        return 1

    init_time = _as_utc(init_time)
    steps = list(steps)
    if not steps:
        raise ValueError("At least one forecast step is required.")
    tasks = _build_tasks(client, model_prefix, init_time, steps)
    worker = _make_worker(client, grid, init_time)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pending: deque[tuple[_Task, concurrent.futures.Future[_CroppedField]]] = deque()
    written = 0
    try:
        with (
            h5netcdf.File(out_path, "w") as f,
            concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor,
        ):
            task_iter = iter(tasks)

            def _submit_next() -> None:
                task = next(task_iter, None)
                if task is not None:
                    pending.append((task, executor.submit(worker, task)))

            for _ in range(max(1, 2 * max_workers)):
                _submit_next()

            reference: _CroppedField | None = None
            attrs_written: set[str] = set()
            try:
                while pending:
                    task, future = pending.popleft()
                    field = future.result()
                    _submit_next()

                    if reference is None:
                        reference = field
                        _init_output(f, field, grid, steps, init_time, model_prefix)
                    elif not (
                        np.array_equal(field.y, reference.y)
                        and np.array_equal(field.x, reference.x)
                    ):
                        raise RuntimeError(
                            f"{task.key}: cropped grid differs from the first file in the run "
                            f"(shape {field.data.shape} vs {reference.data.shape})"
                        )

                    variable = f.variables[task.short_name]
                    variable[task.step_index, :, :] = field.data
                    if task.short_name not in attrs_written:
                        for attr, value in field.attrs.items():
                            variable.attrs[attr] = value
                        variable.attrs["coordinates"] = "forecast_reference_time"
                        attrs_written.add(task.short_name)
                    written += 1
            except BaseException:
                for _, fut in pending:
                    fut.cancel()
                raise

            f.attrs["ocf_complete"] = np.int8(1)
    except BaseException:
        out_path.unlink(missing_ok=True)
        raise

    logger.info("Wrote %d fields for %s %s to %s", written, model_prefix, init_time, out_path)
    return written


def download_global_partition(
    client: MetOfficeAwsClient,
    init_time: dt.datetime,
    out_path: Path,
    bbox_nwse: Sequence[float] = (63.0, -12.0, 35.0, 26.0),
    steps: Iterable[int] = range(55),
    max_workers: int = 16,
) -> int:
    """Download the MetOffice Global 10km run for `init_time`, cropped to `bbox_nwse`.

    Writes a NetCDF4 file with dims `(step, latitude, longitude)` and one variable per short key
    in `VARIABLES`.
    """
    n, w, s, e = (float(v) for v in bbox_nwse)
    grid = _GridSpec(
        src_y="latitude",
        src_x="longitude",
        out_y="latitude",
        out_x="longitude",
        y_bounds=(s, n),
        x_bounds=(w, e),
        wrap_longitude=True,
    )
    return _download_partition(
        client, init_time, out_path, GLOBAL_MODEL_PREFIX, grid, steps, max_workers
    )


def download_ukv_partition(
    client: MetOfficeAwsClient,
    init_time: dt.datetime,
    out_path: Path,
    y_bounds: tuple[float, float] = (-576000.0, 700000.0),
    x_bounds: tuple[float, float] = (-576000.0, 332000.0),
    steps: Iterable[int] = range(55),
    max_workers: int = 16,
) -> int:
    """Download the MetOffice UKV 2km run for `init_time`, cropped to the LAEA bounds.

    Writes a NetCDF4 file with dims `(step, y_laea, x_laea)` (639 x 455 on the 2km grid).
    """
    grid = _GridSpec(
        src_y="projection_y_coordinate",
        src_x="projection_x_coordinate",
        out_y="y_laea",
        out_x="x_laea",
        y_bounds=(float(y_bounds[0]), float(y_bounds[1])),
        x_bounds=(float(x_bounds[0]), float(x_bounds[1])),
        projection=UKV_LAEA_PROJECTION,
    )
    return _download_partition(
        client, init_time, out_path, UKV_MODEL_PREFIX, grid, steps, max_workers
    )
