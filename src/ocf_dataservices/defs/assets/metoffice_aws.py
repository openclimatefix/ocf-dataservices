import dagster as dg
from metofficeaws_data.download import download_global_partition, download_ukv_partition
from metofficeaws_data.processing import (
    process_metoffice_aws_global_west_europe,
    process_metoffice_aws_ukv,
)
from metofficeaws_data.schema import MetOfficeAwsGlobalWestEuropeSchema, MetOfficeAwsUkvSchema

from ocf_dataservices.defs.assets._factory import build_l0_l1_assets

# The public bucket's archive begins with the 2024-11-28T18:00Z run of both models.
# end_offset=-1 adds one 6h window of lag so runs are ~6-12h old when scheduled.
metoffice_aws_partitions = dg.TimeWindowPartitionsDefinition(
    cron_schedule="0 0,6,12,18 * * *",
    start="2024-11-28T18:00",
    timezone="UTC",
    fmt="%Y-%m-%dT%H:%M",
    end_offset=-1,
)

l0_metoffice_aws_ukv_uk_v1, l1_metoffice_aws_ukv_uk_v1 = build_l0_l1_assets(
    provider="metoffice_aws",
    name="ukv_uk",
    partitions_def=metoffice_aws_partitions,
    client_resource_key="metoffice_aws_client",
    download_fn=download_ukv_partition,
    process_fn=process_metoffice_aws_ukv,
    schema=MetOfficeAwsUkvSchema,
    l0_io_manager_key="l0_netcdf_io_manager",
    file_suffix=".nc",
    retry_on_missing=True,
)

(
    l0_metoffice_aws_global_west_europe_v1,
    l1_metoffice_aws_global_west_europe_v1,
) = build_l0_l1_assets(
    provider="metoffice_aws",
    name="global_west_europe",
    partitions_def=metoffice_aws_partitions,
    client_resource_key="metoffice_aws_client",
    download_fn=download_global_partition,
    process_fn=process_metoffice_aws_global_west_europe,
    schema=MetOfficeAwsGlobalWestEuropeSchema,
    l0_io_manager_key="l0_netcdf_io_manager",
    file_suffix=".nc",
    retry_on_missing=True,
)
