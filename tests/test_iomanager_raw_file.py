import tempfile
import unittest
from pathlib import Path

import dagster as dg
import h5netcdf
import numpy as np

from ocf_dataservices.resources.iomanager_raw_file import RawFileIOManager

ASSET_KEY = dg.AssetKey(["nwp", "l0_test_v1"])
PARTITION = "2025-01-01T06:00"


def _write_netcdf(path: Path, complete: bool = True) -> None:
    with h5netcdf.File(path, "w") as f:
        f.dimensions["x"] = 5000
        f.create_variable("data", ("x",), data=np.random.default_rng(0).random(5000))
        if complete:
            f.attrs["ocf_complete"] = np.int8(1)


def _write_grib(path: Path) -> None:
    path.write_bytes(b"GRIB" + b"\x00" * 200_000 + b"7777")


class TestRawFileIOManager(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.base = self.root / "l0"
        self.scratch = self.root / "scratch"
        self.scratch.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _context(self) -> dg.OutputContext:
        return dg.build_output_context(asset_key=ASSET_KEY, partition_key=PARTITION)

    def test_target_path_uses_normalised_extension(self) -> None:
        for ext in (".nc", "nc"):
            manager = RawFileIOManager(base_path=str(self.base), file_extension=ext)
            self.assertEqual(
                manager._resolve_target_path(ASSET_KEY, PARTITION),
                self.base / "nwp" / "l0_test_v1" / "2025" / f"{PARTITION}.nc",
            )
            self.assertEqual(
                manager._resolve_target_path(ASSET_KEY),
                self.base / "nwp" / "l0_test_v1" / "data.nc",
            )
        default = RawFileIOManager(base_path=str(self.base))
        self.assertEqual(default._resolve_target_path(ASSET_KEY).suffix, ".grib")

    def test_netcdf_output_is_moved_atomically_and_detected(self) -> None:
        manager = RawFileIOManager(base_path=str(self.base), file_extension=".nc")
        source = self.scratch / "download.nc"
        _write_netcdf(source)
        self.assertIsNone(manager.existing_partition(ASSET_KEY, PARTITION))

        manager.handle_output(self._context(), source)

        target = manager._resolve_target_path(ASSET_KEY, PARTITION)
        self.assertFalse(source.exists())
        self.assertTrue(target.is_file())
        self.assertEqual(manager.existing_partition(ASSET_KEY, PARTITION), target)
        self.assertEqual([p.name for p in target.parent.iterdir()], [target.name])

        # Re-emitting the already-stored path (skip branch) leaves it in place
        manager.handle_output(self._context(), target)
        self.assertTrue(target.is_file())

    def test_incomplete_netcdf_is_rejected_and_removed(self) -> None:
        manager = RawFileIOManager(base_path=str(self.base), file_extension=".nc")
        source = self.scratch / "partial.nc"
        _write_netcdf(source, complete=False)
        with self.assertRaises(dg.DagsterInvariantViolationError):
            manager.handle_output(self._context(), source)
        self.assertFalse(source.exists())
        self.assertFalse(manager._resolve_target_path(ASSET_KEY, PARTITION).exists())

    def test_grib_manager_rejects_netcdf_and_accepts_grib(self) -> None:
        manager = RawFileIOManager(base_path=str(self.base))
        nc_source = self.scratch / "wrong.grib"
        _write_netcdf(nc_source)
        with self.assertRaises(dg.DagsterInvariantViolationError):
            manager.handle_output(self._context(), nc_source)

        grib_source = self.scratch / "ok.grib"
        _write_grib(grib_source)
        manager.handle_output(self._context(), grib_source)
        self.assertEqual(
            manager.existing_partition(ASSET_KEY, PARTITION),
            manager._resolve_target_path(ASSET_KEY, PARTITION),
        )

    def test_cross_device_copy_and_cleanup_on_failure(self) -> None:
        import errno
        import os
        from unittest.mock import patch

        source = self.scratch / "download.nc"
        _write_netcdf(source)
        target_dir = self.base / "out"
        target_dir.mkdir(parents=True)
        target = target_dir / "data.nc"

        real_replace = os.replace

        def exdev_on_first_call(src: Path | str, dst: Path | str) -> None:
            if Path(src) == source:
                raise OSError(errno.EXDEV, "Cross-device link")
            real_replace(src, dst)

        with patch("os.replace", side_effect=exdev_on_first_call):
            RawFileIOManager._atomic_move(source, target)
        self.assertFalse(source.exists())
        self.assertTrue(target.is_file())
        self.assertEqual([p.name for p in target_dir.iterdir()], ["data.nc"])

        # Failed replace after copy cleans up the unique temporary file
        source2 = self.scratch / "download2.nc"
        _write_netcdf(source2)
        bad_target = target_dir / "dir_target.nc"
        bad_target.mkdir()
        with self.assertRaises(OSError):
            RawFileIOManager._copy_and_replace(source2, bad_target)
        self.assertTrue(source2.exists())
        self.assertEqual(sorted(p.name for p in target_dir.iterdir()), ["data.nc", "dir_target.nc"])

    def test_metoffice_aws_l0_asset_retries_only_recent_missing_partitions(self) -> None:
        from unittest.mock import MagicMock

        from ocf_dataservices.defs.assets.metoffice_aws import (
            l0_metoffice_aws_global_west_europe_v1,
            metoffice_aws_partitions,
        )

        l0_io = RawFileIOManager(base_path=str(self.base), file_extension=".nc")
        aws_res = MagicMock()
        aws_res.get_client.return_value.list_run_objects.return_value = set()

        recent_key = metoffice_aws_partitions.get_last_partition_key()
        assert recent_key is not None
        with (
            dg.build_asset_context(
                partition_key=recent_key,
                resources={
                    "l0_netcdf_io_manager": l0_io,
                    "metoffice_aws_client": aws_res,
                },
            ) as ctx_recent,
            self.assertRaises(dg.RetryRequested),
        ):
            l0_metoffice_aws_global_west_europe_v1(ctx_recent)
        aws_res.get_client.return_value.close.assert_called()

        # Expired (> 48h old) partition raises FileNotFoundError immediately without retrying
        with (
            dg.build_asset_context(
                partition_key="2024-11-28T18:00",
                resources={
                    "l0_netcdf_io_manager": l0_io,
                    "metoffice_aws_client": aws_res,
                },
            ) as ctx_old,
            self.assertRaises(FileNotFoundError),
        ):
            l0_metoffice_aws_global_west_europe_v1(ctx_old)

        # Corrupt data (RuntimeError) on a recent partition fails immediately without retrying
        aws_res.get_client.return_value.list_run_objects.side_effect = RuntimeError("bad grid")
        with (
            dg.build_asset_context(
                partition_key=recent_key,
                resources={
                    "l0_netcdf_io_manager": l0_io,
                    "metoffice_aws_client": aws_res,
                },
            ) as ctx_bad,
            self.assertRaises(RuntimeError),
        ):
            l0_metoffice_aws_global_west_europe_v1(ctx_bad)


if __name__ == "__main__":
    unittest.main()
