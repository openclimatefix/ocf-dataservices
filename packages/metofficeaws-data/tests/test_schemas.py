import unittest

import numpy as np
import xarray as xr
from metofficeaws_data.schema import MetOfficeAwsGlobalWestEuropeSchema, MetOfficeAwsUkvSchema
from pandera.errors import SchemaError

_VAR_NAMES = [
    "total_cloud_cover_atmosphere",
    "high_cloud_cover",
    "medium_cloud_cover",
    "low_cloud_cover",
    "visibility",
    "relative_humidity_2m",
    "pressure_reduced_to_mean_sea_level",
    "total_precipitation_rate",
    "snow_depth",
    "downward_long_wave_radiation_flux_surface",
    "downward_short_wave_radiation_flux_surface",
    "temperature_2m",
    "wind_u_10m",
    "wind_v_10m",
]


def _fill_value(name: str) -> float:
    if "pressure" in name:
        return 101325.0
    if "humidity" in name or "cloud" in name:
        return 50.0
    if "visibility" in name:
        return 10000.0
    return 0.0


def _make_dataset(
    dims: tuple[str, ...],
    y: list[float],
    x: list[float],
    max_step_hours: int = 54,
) -> xr.Dataset:
    return xr.Dataset(
        data_vars={
            name: (dims, np.full((1, 2, len(y), len(x)), _fill_value(name), dtype=np.float32))
            for name in _VAR_NAMES
        },
        coords={
            "init_time": [np.datetime64("2025-01-01T00:00", "ns")],
            "step": np.array([0, max_step_hours], dtype="timedelta64[h]").astype("timedelta64[ns]"),
            dims[2]: np.asarray(y, dtype=np.float64),
            dims[3]: np.asarray(x, dtype=np.float64),
            "um_version": ("init_time", np.array(["13.8"], dtype="<U64")),
            "grid_version": ("init_time", np.array(["1.7.0"], dtype="<U64")),
            "ingested_at": ("init_time", [np.datetime64("2025-01-01T05:00", "ns")]),
        },
    )


class TestMetOfficeAwsSchemas(unittest.TestCase):
    def test_schema_dims_chunks_and_14_variables(self) -> None:
        for schema in (MetOfficeAwsGlobalWestEuropeSchema, MetOfficeAwsUkvSchema):
            data_vars = schema.to_schema().data_vars or {}
            self.assertEqual(sorted(data_vars), sorted(_VAR_NAMES))
            self.assertEqual(tuple(schema._chunks), schema.dims())
            self.assertEqual(tuple(schema._shards), schema.dims())
            self.assertEqual(schema.append_dim(), "init_time")
        self.assertEqual(
            MetOfficeAwsGlobalWestEuropeSchema.dims(),
            ("init_time", "step", "latitude", "longitude"),
        )
        self.assertEqual(MetOfficeAwsUkvSchema.dims(), ("init_time", "step", "y_laea", "x_laea"))

    def test_global_schema_passes_and_rejects_out_of_bounds(self) -> None:
        dims = MetOfficeAwsGlobalWestEuropeSchema.dims()
        MetOfficeAwsGlobalWestEuropeSchema.validate(
            _make_dataset(dims, [62.95, 35.02], [-11.88, 25.95])
        )
        with self.assertRaises(SchemaError):
            MetOfficeAwsGlobalWestEuropeSchema.validate(
                _make_dataset(dims, [62.95, 35.02], [-11.88, 25.95], max_step_hours=55)
            )
        with self.assertRaises(SchemaError):
            MetOfficeAwsGlobalWestEuropeSchema.validate(
                _make_dataset(dims, [91.0, 35.02], [-11.88, 25.95])
            )
        with self.assertRaises(SchemaError):
            MetOfficeAwsGlobalWestEuropeSchema.validate(
                _make_dataset(dims, [62.95, 35.02], [-181.0, 25.95])
            )

    def test_ukv_schema_passes_and_rejects_out_of_bounds(self) -> None:
        dims = MetOfficeAwsUkvSchema.dims()
        MetOfficeAwsUkvSchema.validate(
            _make_dataset(dims, [700000.0, -576000.0], [-576000.0, 332000.0])
        )
        with self.assertRaises(SchemaError):
            MetOfficeAwsUkvSchema.validate(
                _make_dataset(dims, [702000.0, -576000.0], [-576000.0, 332000.0])
            )
        with self.assertRaises(SchemaError):
            MetOfficeAwsUkvSchema.validate(
                _make_dataset(dims, [700000.0, -576000.0], [-576000.0, 334000.0])
            )

    def test_schema_rejects_out_of_range_rh_and_null_temperature(self) -> None:
        dims = MetOfficeAwsUkvSchema.dims()
        ds = _make_dataset(dims, [700000.0, -576000.0], [-576000.0, 332000.0])
        ds["relative_humidity_2m"][:] = 121.0
        with self.assertRaises(SchemaError):
            MetOfficeAwsUkvSchema.validate(ds)
        ds = _make_dataset(dims, [700000.0, -576000.0], [-576000.0, 332000.0])
        ds["temperature_2m"][0, 0, 0, 0] = np.nan
        with self.assertRaises(SchemaError):
            MetOfficeAwsUkvSchema.validate(ds)


if __name__ == "__main__":
    unittest.main()
