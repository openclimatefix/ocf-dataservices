# metofficeaws-data

Downloads and validates MetOffice Unified Model (UM) deterministic forecasts from the
[Met Office atmospheric model data](https://registry.opendata.aws/met-office-uk-deterministic/)
AWS Open Data bucket (`met-office-atmospheric-model-data`, anonymous HTTPS access, archive from
the `2024-11-28T18:00Z` run onwards).

## Products

| Product | S3 prefix | Grid | Steps | Schema |
|---|---|---|---|---|
| `ukv_uk` | `uk-deterministic-2km` | LAEA 2km cropped to `y_laea` 639 × `x_laea` 455 | 0–54h | `MetOfficeAwsUkvSchema` |
| `global_west_europe` | `global-deterministic-10km` | Regular lat/lon ~10km cropped to `[63, -12, 35, 26]` (299 × 270) | 0–54h | `MetOfficeAwsGlobalWestEuropeSchema` |

Each run stores one NetCDF4 file per variable per step:
`<model>/<init:%Y%m%dT%H%MZ>/<valid:%Y%m%dT%H%MZ>-PT<step:04d>H00M-<slug>.nc`. Both products use
the same 14 fields (`VARIABLES` in `download.py`): total/high/medium/low cloud, visibility,
screen-level relative humidity and temperature, mean sea-level pressure, precipitation rate, snow
depth water equivalent, downward long-/short-wave radiation, and 10m wind speed and direction
(converted to `wind_u_10m` / `wind_v_10m`).

## L0 file format

`download_ukv_partition` / `download_global_partition` list the run once, fail fast if any of the
`14 × len(steps)` keys is missing, then fetch and crop the files in parallel and write them
slice-by-slice into a single NetCDF4 file with dims `(step, latitude, longitude)` or
`(step, y_laea, x_laea)`. Variables keep their source `units`, `standard_name`, and
`cell_methods`. The root attribute `ocf_complete=1` is written last; files without it are rejected
by `schemas.validation.is_valid_netcdf_file` and by the L1 reader.

## Layout

- `client.py`: `MetOfficeAwsClient` (paginated S3 listing and full GETs with retry/backoff over
  thread-local keep-alive connections).
- `download.py`: `download_ukv_partition` and `download_global_partition`.
- `schema.py`: `MetOfficeAwsUkvSchema` and `MetOfficeAwsGlobalWestEuropeSchema`.
- `processing.py`: `_read_raw_netcdf`, `_validate_and_preconvert_units` (strict units allowlist),
  `_transform`, and the validated entrypoints `process_metoffice_aws_ukv` and
  `process_metoffice_aws_global_west_europe`.
- `cli.py`: Standalone CLI entrypoint (`metofficeaws-data`). Set `METOFFICE_AWS_BUCKET_URL` to
  override the bucket endpoint.
