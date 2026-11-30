import dagster as dg
from metofficeaws_data.client import AWS_DEFAULT_BUCKET_URL, MetOfficeAwsClient


class DagsterMetOfficeAwsClient(dg.ConfigurableResource):
    """Dagster resource wrapper for the anonymous MetOffice AWS Open Data bucket client."""

    bucket_url: str = AWS_DEFAULT_BUCKET_URL

    def get_client(self) -> MetOfficeAwsClient:
        return MetOfficeAwsClient(bucket_url=self.bucket_url)
