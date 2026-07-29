# Production cloud mappings

The Python package provides the portable domain, quality, ML, and storage contracts. At
enterprise scale, run the same container or translate the processors to the provider's
distributed engine while preserving the contracts.

## AWS

1. Amazon DMS, Kinesis, MSK, AppFlow, or DataSync lands source data.
2. EventBridge starts Step Functions; Glue or EMR runs the container/Spark translation.
3. S3 stores versioned Bronze, Silver, and Gold objects; use Iceberg for mutable tables.
4. Glue Data Catalog and Lake Formation govern tables; DataZone publishes products.
5. Athena/Redshift serves Gold; SageMaker AI trains models; Bedrock may consume approved
   insight documents. CloudWatch receives quality, freshness, model, and drift metrics.

Security baseline: IAM roles, KMS encryption, VPC endpoints, CloudTrail, Macie, bucket
versioning, and Object Lock where evidence retention requires immutability.

## Microsoft Azure

1. Azure Data Factory, Event Hubs, or Databricks Auto Loader ingests sources.
2. ADF or Lakeflow Jobs orchestrates; Azure Databricks executes the scalable translation.
3. ADLS Gen2 stores Bronze/Silver/Gold; use Delta Lake for ACID merge and time travel.
4. Unity Catalog governs data and model assets; Microsoft Purview supplies enterprise
   catalog and classification.
5. Databricks SQL and Power BI serve Gold; Azure ML or Mosaic AI handles ML; Azure AI
   Foundry may consume entitlement-filtered products. Azure Monitor receives telemetry.

Security baseline: managed identity/workload identity, Key Vault, private endpoints,
customer-managed keys, diagnostic logs, and hierarchical namespace ACLs.

## Google Cloud

1. Datastream, Pub/Sub, Storage Transfer Service, or Data Fusion ingests sources.
2. Workflows or Cloud Composer orchestrates; Dataflow, Dataproc, or BigQuery SQL performs
   distributed transformations.
3. Cloud Storage/BigLake or BigQuery stores Bronze/Silver/Gold products.
4. Dataplex Universal Catalog supplies discovery, quality, and governance; IAM and
   Sensitive Data Protection enforce access and classification.
5. BigQuery and Looker serve Gold; Vertex AI trains and deploys models; Cloud Monitoring
   and Audit Logs capture operations.

Security baseline: workload identity federation, service-account impersonation, CMEK,
VPC Service Controls, Private Google Access, organization policies, and audit logging.

## Portability boundary

Keep business rules, quality definitions, model features, and dataset contracts portable.
Allow orchestration, distributed processing, catalogs, policy engines, observability, and
serving systems to remain provider-native. This avoids a lowest-common-denominator design
while preserving a single source of business truth.

