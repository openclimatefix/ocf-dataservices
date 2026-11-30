import dagster as dg
from ceda_data.download import download_global_partition, download_ukv_partition
from ceda_data.processing import process_ceda_global_west_europe, process_ceda_ukv
from ceda_data.schema import CedaGlobalWestEuropeSchema, CedaUkvSchema

from ocf_dataservices.defs.assets._factory import build_l0_l1_assets

ceda_ukv_partitions = dg.TimeWindowPartitionsDefinition(
    cron_schedule="0 0,6,12,18 * * *",
    start="2017-06-01T00:00",
    timezone="UTC",
    fmt="%Y-%m-%dT%H:%M",
    end_offset=-20,  # 20 * 6h = 5-day lag for CEDA archive availability
)

ceda_global_partitions = dg.TimeWindowPartitionsDefinition(
    cron_schedule="0 0,12 * * *",
    start="2017-06-01T00:00",
    timezone="UTC",
    fmt="%Y-%m-%dT%H:%M",
    end_offset=-10,  # 10 * 12h = 5-day lag for CEDA archive availability
)

l0_ceda_ukv_uk_v1, l1_ceda_ukv_uk_v1 = build_l0_l1_assets(
    provider="ceda",
    name="ukv_uk",
    partitions_def=ceda_ukv_partitions,
    client_resource_key="ceda_client",
    download_fn=download_ukv_partition,
    process_fn=process_ceda_ukv,
    schema=CedaUkvSchema,
)

l0_ceda_global_west_europe_v1, l1_ceda_global_west_europe_v1 = build_l0_l1_assets(
    provider="ceda",
    name="global_west_europe",
    partitions_def=ceda_global_partitions,
    client_resource_key="ceda_client",
    download_fn=download_global_partition,
    process_fn=process_ceda_global_west_europe,
    schema=CedaGlobalWestEuropeSchema,
)
