from collections.abc import Sequence
from pathlib import Path

import h5netcdf
import numpy as np
import xarray as xr
from schemas.dim_order import enforce_dim_order
from schemas.nwp_coordinates import utc_now_coord
from schemas.um_grib import normalize_um_variables
from schemas.validation import validates

from .schema import MetOfficeAwsGlobalWestEuropeSchema, MetOfficeAwsUkvSchema

# Allowed `units` attribute per raw short variable name. Anything else is rejected so that a
# silent upstream unit change cannot produce wrongly scaled L1 data.
_ALLOWED_UNITS: dict[str, tuple[str, ...]] = {
    "tcc": ("1", "(0 - 1)", "%"),
    "hcc": ("1", "(0 - 1)", "%"),
    "mcc": ("1", "(0 - 1)", "%"),
    "lcc": ("1", "(0 - 1)", "%"),
    "r2": ("1", "(0 - 1)", "%"),
    "t2m": ("K",),
    "prmsl": ("Pa", "hPa"),
    "vis": ("m",),
    "dswrf": ("W m-2", "W/m2"),
    "dlwrf": ("W m-2", "W/m2"),
    "si10": ("m s-1", "m/s"),
    "wdir": ("degrees", "degree", "deg"),
    "prate": ("m s-1", "kg m-2 s-1", "mm s-1"),
    "sdwe": ("m", "kg m-2"),
}

# Units of the canonical L1 variables after `normalize_um_variables` has converted the data
_L1_UNITS: dict[str, str] = {
    "total_cloud_cover_atmosphere": "%",
    "high_cloud_cover": "%",
    "medium_cloud_cover": "%",
    "low_cloud_cover": "%",
    "relative_humidity_2m": "%",
    "temperature_2m": "degC",
    "pressure_reduced_to_mean_sea_level": "Pa",
    "visibility": "m",
    "total_precipitation_rate": "kg m-2 s-1",
    "snow_depth": "m",
    "downward_long_wave_radiation_flux_surface": "W m-2",
    "downward_short_wave_radiation_flux_surface": "W m-2",
    "wind_u_10m": "m s-1",
    "wind_v_10m": "m s-1",
}

_STEP_UNITS: dict[str, str] = {
    "hours": "h",
    "hour": "h",
    "h": "h",
    "minutes": "m",
    "minute": "m",
    "seconds": "s",
    "second": "s",
    "s": "s",
}


def _read_raw_netcdf(nc_path: Path | str) -> xr.Dataset:
    """Load a complete L0 NetCDF file written by `metofficeaws_data.download` into memory."""
    with h5netcdf.File(nc_path, "r") as f:
        complete = int(np.asarray(f.attrs.get("ocf_complete", 0)).item())
    if complete != 1:
        raise ValueError(f"L0 file {nc_path} is incomplete (missing `ocf_complete=1`).")
    with xr.open_dataset(nc_path, engine="h5netcdf", decode_timedelta=False) as ds:
        return ds.load()


def _validate_and_preconvert_units(ds: xr.Dataset) -> xr.Dataset:
    """Check every known variable's `units` and convert to the units expected downstream.

    Fraction variables (cloud, relative humidity) and Kelvin temperature are left for
    `normalize_um_variables` to scale. Pressure is converted to Pa, precipitation to
    `kg m-2 s-1`, snow depth to metres of water equivalent, and non-negative fields are clipped.
    Wind direction is set to 0 where the wind speed is 0 so calm wind yields `u = v = 0`.
    """
    ds = ds.copy()
    units: dict[str, str] = {}
    for name in ds.data_vars:
        key = str(name)
        if key not in _ALLOWED_UNITS:
            continue
        raw = ds[key].attrs.get("units")
        if raw is None:
            raise ValueError(f"Variable {key!r} has no `units` attribute.")
        units[key] = str(raw).strip()
        if units[key] not in _ALLOWED_UNITS[key]:
            raise ValueError(
                f"Variable {key!r} has unexpected units {units[key]!r}; "
                f"allowed: {_ALLOWED_UNITS[key]}"
            )

    def _replace(key: str, da: xr.DataArray, **attr_updates: str) -> None:
        ds[key] = da.assign_attrs({**ds[key].attrs, **attr_updates})

    if units.get("prmsl") == "hPa":
        _replace("prmsl", ds["prmsl"] * 100.0, units="Pa")
    if units.get("sdwe") == "kg m-2":
        # 1 kg m-2 of water == 1 mm liquid water equivalent
        _replace("sdwe", ds["sdwe"] / 1000.0, units="m")
    for key in ("vis", "si10", "sdwe"):
        if key in units:
            _replace(key, ds[key].clip(min=0.0))
    if "prate" in units:
        prate = ds["prate"]
        if units["prate"] == "m s-1":
            # Liquid water equivalent: 1 m s-1 of water == 1000 kg m-2 s-1 (1 mm s-1 == 1 kg m-2 s-1)
            prate = prate * 1000.0
        _replace("prate", prate.clip(min=0.0), units="kg m-2 s-1")
    if "wdir" in units and "si10" in units:
        _replace("wdir", xr.where(ds["si10"] == 0, 0.0, ds["wdir"]))

    return ds


def _to_init_time(ds: xr.Dataset) -> xr.Dataset:
    """Rename the run time coordinate to a 1D `init_time` dimension of `datetime64[ns]`."""
    for candidate in ("forecast_reference_time", "time"):
        if candidate in ds.data_vars:
            ds = ds.set_coords(candidate)
    if "init_time" not in ds.coords:
        if "forecast_reference_time" in ds.coords:
            ds = ds.drop_vars("time", errors="ignore").rename(
                {"forecast_reference_time": "init_time"}
            )
        elif "time" in ds.coords:
            ds = ds.rename({"time": "init_time"})
        elif "init_time" in ds.attrs:
            raw_init = str(ds.attrs["init_time"]).removesuffix("Z")
            ds = ds.assign_coords(init_time=np.datetime64(raw_init, "ns"))
        else:
            raise ValueError("Dataset has no forecast_reference_time, time, or init_time.")

    values = np.atleast_1d(np.asarray(ds["init_time"].values))
    if not np.issubdtype(values.dtype, np.datetime64):
        raise ValueError(f"init_time must be datetime-like, got dtype {values.dtype}")
    values = values.astype("datetime64[ns]")
    if "init_time" in ds.dims:
        return ds.assign_coords(init_time=("init_time", values))
    ds = ds.drop_vars("init_time")
    return ds.expand_dims(init_time=values)


def _to_step(ds: xr.Dataset) -> xr.Dataset:
    """Rename `forecast_period` to `step` and ensure `timedelta64[ns]` values."""
    if "step" not in ds.coords and "forecast_period" in ds.coords:
        ds = ds.rename({"forecast_period": "step"})
    if "step" not in ds.coords:
        raise ValueError("Dataset has no step/forecast_period coordinate.")
    step = ds["step"]
    if np.issubdtype(step.dtype, np.timedelta64):
        values = step.values.astype("timedelta64[ns]")
    else:
        units = str(step.attrs.get("units", "hours")).strip().lower()
        if units not in _STEP_UNITS:
            raise ValueError(f"Unsupported step units {units!r}")
        values = (
            np.asarray(step.values).astype(np.int64).astype(f"timedelta64[{_STEP_UNITS[units]}]")
        ).astype("timedelta64[ns]")
    if "step" not in ds.dims:
        ds = ds.drop_vars("step").expand_dims(step=values)
    else:
        ds = ds.assign_coords(step=("step", values))
    ds["step"].attrs = {}
    return ds


def _sort_and_slice_spatial(
    ds: xr.Dataset,
    bbox_nwse: Sequence[float] | None,
) -> xr.Dataset:
    """Order spatial dims (lat/y descending, lon/x ascending) and crop to `bbox_nwse`."""
    if "latitude" in ds.dims and "longitude" in ds.dims:
        if float(ds.longitude.max()) > 180:
            ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180))
        ds = ds.sortby("latitude", ascending=False).sortby("longitude")
        if bbox_nwse is not None:
            n, w, s, e = bbox_nwse
            ds = ds.sel(latitude=slice(n, s), longitude=slice(w, e))
            if ds.sizes["latitude"] == 0 or ds.sizes["longitude"] == 0:
                raise ValueError(
                    f"Empty spatial slice for bbox {bbox_nwse}: sizes={dict(ds.sizes)}"
                )
    elif "y_laea" in ds.dims and "x_laea" in ds.dims:
        ds = ds.sortby("y_laea", ascending=False).sortby("x_laea")
    return ds


def _transform(
    ds: xr.Dataset,
    dims: Sequence[str],
    bbox_nwse: Sequence[float] | None = None,
) -> xr.Dataset:
    """Rename coordinates, convert units, slice, and reorder dimensions to match `dims`."""
    rename = {
        k: v
        for k, v in {
            "projection_y_coordinate": "y_laea",
            "projection_x_coordinate": "x_laea",
        }.items()
        if k in ds.variables
    }
    ds = ds.rename(rename)
    ds = _to_step(_to_init_time(ds))
    ds = _sort_and_slice_spatial(ds, bbox_nwse)

    um_version = str(ds.attrs.get("um_version") or "unknown")
    grid_version = str(
        ds.attrs.get("mosg__grid_version") or ds.attrs.get("grid_version") or "unknown"
    )
    dswrf_cell_methods = ds["dswrf"].attrs.get("cell_methods") if "dswrf" in ds.data_vars else None

    ds = _validate_and_preconvert_units(ds)
    ds, schema_vars = normalize_um_variables(ds)

    if dswrf_cell_methods is not None and "downward_short_wave_radiation_flux_surface" in ds:
        ds["downward_short_wave_radiation_flux_surface"].attrs["cell_methods"] = dswrf_cell_methods

    for var in ds.data_vars:
        ds[var] = ds[var].astype(np.float32, copy=False)
        if str(var) in _L1_UNITS:
            ds[var].attrs["units"] = _L1_UNITS[str(var)]

    spatial = [d for d in dims if d not in ("init_time", "step")]
    ds = ds.assign_coords({d: ds[d].astype(np.float64) for d in spatial if d in ds.coords})

    extra_coords = [c for c in ds.coords if c not in dims]
    if extra_coords:
        ds = ds.drop_vars(extra_coords, errors="ignore")

    n_init = ds.sizes["init_time"]
    ds = ds.assign_coords(
        um_version=("init_time", np.full(n_init, um_version, dtype="<U64")),
        grid_version=("init_time", np.full(n_init, grid_version, dtype="<U64")),
        ingested_at=utc_now_coord(n_init),
    )
    return enforce_dim_order(ds, dims, keep_vars=schema_vars)


@validates(MetOfficeAwsGlobalWestEuropeSchema)
def process_metoffice_aws_global_west_europe(
    nc_path: Path | str,
    bbox_nwse: Sequence[float] = (63.0, -12.0, 35.0, 26.0),
) -> xr.Dataset:
    """Process an L0 Global 10km NetCDF file, validated against the West Europe schema."""
    return _transform(
        _read_raw_netcdf(nc_path),
        dims=MetOfficeAwsGlobalWestEuropeSchema.dims(),
        bbox_nwse=bbox_nwse,
    )


@validates(MetOfficeAwsUkvSchema)
def process_metoffice_aws_ukv(nc_path: Path | str) -> xr.Dataset:
    """Process an L0 UKV 2km NetCDF file, validated against MetOfficeAwsUkvSchema."""
    return _transform(_read_raw_netcdf(nc_path), dims=MetOfficeAwsUkvSchema.dims())
