import datetime as dt
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import dagster as dg
import xarray as xr

_LIVE_RETRY_WINDOW = dt.timedelta(hours=48)


def build_l0_l1_assets(
    provider: str,
    name: str,
    partitions_def: dg.TimeWindowPartitionsDefinition,
    client_resource_key: str,
    download_fn: Callable[[Any, dt.datetime, Path], int],
    process_fn: Callable[[Path | str], xr.Dataset],
    schema: type,
    l0_io_manager_key: str = "l0_io_manager",
    file_suffix: str = ".grib",
    retry_on_missing: bool = False,
) -> tuple[dg.AssetsDefinition, dg.AssetsDefinition]:
    """Build the paired L0 download + L1 Icechunk assets for a file-based NWP product."""
    l0_name = f"l0_{provider}_{name}_v1"
    l1_name = f"l1_{provider}_{name}_v1"
    l0_key = dg.AssetKey(["nwp", l0_name])

    @dg.asset(
        name=l0_name,
        key_prefix="nwp",
        partitions_def=partitions_def,
        group_name="L0",
        io_manager_key=l0_io_manager_key,
        pool=provider,
        required_resource_keys={client_resource_key, l0_io_manager_key},
    )
    def l0_asset(context: dg.AssetExecutionContext) -> dg.Output[Path]:
        """Download raw partition files into one local L0 file."""
        io_manager = getattr(context.resources, l0_io_manager_key)
        existing_path = io_manager.existing_partition(context.asset_key, context.partition_key)
        if existing_path is not None:
            context.log.info(
                f"Valid L0 file for partition {context.partition_key} already exists at "
                f"{existing_path}. Skipping download."
            )
            return dg.Output(existing_path, metadata={"status": "skipped"})

        partition_time = context.partition_time_window.start
        fd, temp_path = tempfile.mkstemp(
            suffix=file_suffix,
            prefix=f"{provider}_{name}_{partition_time.strftime('%Y%m%d%H%M')}_",
        )
        os.close(fd)
        out_path = Path(temp_path)

        client = getattr(context.resources, client_resource_key).get_client()
        close_client = getattr(client, "close", None)
        try:
            num_files = download_fn(client, partition_time, out_path)
        except FileNotFoundError as exc:
            out_path.unlink(missing_ok=True)
            age = dt.datetime.now(dt.UTC) - partition_time.astimezone(dt.UTC)
            if retry_on_missing and age < _LIVE_RETRY_WINDOW:
                context.log.warning(
                    f"Partition {context.partition_key} for {l0_name} not yet complete: {exc}. "
                    "Requesting retry."
                )
                raise dg.RetryRequested(max_retries=24, seconds_to_wait=900) from exc
            raise
        except Exception:
            out_path.unlink(missing_ok=True)
            raise
        finally:
            if callable(close_client):
                close_client()

        return dg.Output(out_path, metadata={"num_files": num_files})

    @dg.asset(
        name=l1_name,
        key_prefix="nwp",
        partitions_def=partitions_def,
        group_name="L1",
        io_manager_key="l1_io_manager",
        pool=f"l1_{provider}_{name}",
        metadata={"schema": schema},
        automation_condition=dg.AutomationCondition.eager(),
        ins={"l0": dg.AssetIn(key=l0_key)},
    )
    def l1_asset(context: dg.AssetExecutionContext, l0: Path) -> dg.Output[xr.Dataset]:
        """Process L0 raw data into a validated L1 xarray Dataset."""
        return dg.Output(process_fn(l0))

    return l0_asset, l1_asset
