import datetime as dt
import os
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

import xarray as xr
from storage.cli import ProductSpec, run_cli

from .client import AWS_DEFAULT_BUCKET_URL, MetOfficeAwsClient
from .download import download_global_partition, download_ukv_partition
from .processing import process_metoffice_aws_global_west_europe, process_metoffice_aws_ukv
from .schema import MetOfficeAwsGlobalWestEuropeSchema, MetOfficeAwsUkvSchema


def _get_client() -> MetOfficeAwsClient:
    return MetOfficeAwsClient(
        bucket_url=os.getenv("METOFFICE_AWS_BUCKET_URL", AWS_DEFAULT_BUCKET_URL)
    )


def _make_fetcher(
    name: str,
    download_fn: Callable[[MetOfficeAwsClient, dt.datetime, Path], int],
    process_fn: Callable[[Path | str], xr.Dataset],
) -> Callable[[dt.datetime], xr.Dataset]:
    def _fetch(init_time: dt.datetime) -> xr.Dataset:
        with _get_client() as client, tempfile.TemporaryDirectory() as tmp_dir:
            nc_path = Path(tmp_dir) / f"metofficeaws_{name}_{init_time:%Y%m%d%H%M}.nc"
            download_fn(client, init_time, nc_path)
            return process_fn(nc_path)

    return _fetch


PRODUCTS: dict[str, ProductSpec] = {
    "ukv_uk": ProductSpec(
        schema=MetOfficeAwsUkvSchema,
        fetch=_make_fetcher("ukv_uk", download_ukv_partition, process_metoffice_aws_ukv),
        description="MetOffice UKV 2km LAEA (AWS Open Data) cropped to the UK",
    ),
    "global_west_europe": ProductSpec(
        schema=MetOfficeAwsGlobalWestEuropeSchema,
        fetch=_make_fetcher(
            "global_west_europe",
            download_global_partition,
            process_metoffice_aws_global_west_europe,
        ),
        description="MetOffice Global 10km (AWS Open Data) cropped to West Europe",
    ),
}


def main(argv: Sequence[str] | None = None) -> None:
    """Entrypoint for the standalone `metofficeaws-data` CLI."""
    run_cli("metofficeaws-data", PRODUCTS, argv=argv)


if __name__ == "__main__":
    main()
