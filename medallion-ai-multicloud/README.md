# Medallion AI Multi-Cloud

A production-oriented refactor and expansion of the educational
[`yandiandriamasy/medallion-architecture-OOP`](https://github.com/yandiandriamasy/medallion-architecture-OOP)
running-data project.

The reference repository demonstrates OOP transformations from raw `runs.csv` and
`users.csv` into Silver running records and Gold performance tables. This implementation
preserves that domain model while adding typed configuration, cloud-neutral storage,
idempotent versioned outputs, promotion gates, ML scoring, anomaly detection, drift
monitoring, AI-style narratives, tests, and production documentation.

## Architecture

```mermaid
flowchart LR
    A["CSV / CDC / Events"] --> B["Bronze: lossless evidence"]
    B --> C["Silver: typed + deduplicated"]
    C --> D["Gold: activity + performance"]
    C --> E["ML: pace model + anomalies"]
    D --> F["AI insight copilot"]
    E --> F
    G["Quality • lineage • manifests"] --- B
    G --- C
    G --- D
```

## What is improved

- **OOP without tight coupling:** processors depend on an `ObjectStore` interface.
- **One codebase, four runtimes:** local, AWS S3, Azure Blob/ADLS, and Google Cloud Storage.
- **Trusted Silver data:** tolerant date parsing, Fahrenheit/Celsius normalization,
  plausibility checks, deduplication, user reconciliation, and quarantine-aware metrics.
- **Richer Gold products:** best performance by distance, weekly activity, Athlete 360,
  and ML-scored sessions.
- **Data science and ML:** engineered pace, speed, temperature and elevation features;
  grouped holdout evaluation; gradient-boosted pace prediction; Isolation Forest anomalies.
- **Responsible AI:** deterministic insight copilot with a safety boundary and no external
  LLM dependency.
- **MLOps foundations:** model versioning, MAE/R², PSI drift, run manifests, deterministic
  input-derived run identifiers, and portable artifacts.
- **Operational quality:** atomic local writes, native cloud identity chains, structured
  reports, unit tests, type-friendly modules, and optional cloud dependencies.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .

medallion-ai generate-demo
medallion-ai run
```

Outputs are versioned below `data/bronze`, `data/silver`, `data/gold`, and
`data/manifests`. Models and local reports are written below `artifacts/`.

## Cloud execution

The processing code does not change. Set `provider` in the YAML configuration and install
the matching extra.

### AWS

```bash
pip install -e ".[aws]"
```

```yaml
provider: aws
cloud:
  bucket_or_container: my-data-lake
  prefix: medallion-running
```

Authentication uses the normal Boto3 credential chain: workload role, ECS/EKS role,
instance profile, SSO profile, or environment. Recommended production mapping:

- Bronze/Silver/Gold: Amazon S3 or S3 Tables
- Processing: AWS Glue or Amazon EMR
- Catalog/governance: Glue Data Catalog, Lake Formation, DataZone
- Analytics/AI: Athena, Redshift, SageMaker AI, Bedrock
- Orchestration/observability: Step Functions, EventBridge, CloudWatch

### Microsoft Azure

```bash
pip install -e ".[azure]"
```

```yaml
provider: azure
cloud:
  bucket_or_container: medallion
  prefix: running
  azure_account_url: https://ACCOUNT.blob.core.windows.net
```

Authentication uses `DefaultAzureCredential` (managed identity, workload identity, CLI,
or environment). Recommended production mapping:

- Bronze/Silver/Gold: ADLS Gen2 / Delta Lake
- Processing: Azure Databricks, Lakeflow, Spark
- Catalog/governance: Unity Catalog and Microsoft Purview
- Analytics/AI: Databricks SQL, Power BI, Azure ML, Azure AI Foundry
- Orchestration/observability: ADF/Lakeflow Jobs and Azure Monitor

### Google Cloud

```bash
pip install -e ".[gcp]"
```

```yaml
provider: gcp
cloud:
  bucket_or_container: my-data-lake
  prefix: medallion-running
```

Authentication uses Application Default Credentials (workload identity, attached service
account, or local ADC). Recommended production mapping:

- Bronze/Silver/Gold: Cloud Storage, BigLake, or BigQuery
- Processing: Dataflow, Dataproc, BigQuery SQL, Dataform
- Catalog/governance: Dataplex Universal Catalog and IAM
- Analytics/AI: BigQuery, Looker, Vertex AI
- Orchestration/observability: Cloud Composer/Workflows and Cloud Monitoring

## ML design

The pace model uses a group-aware split by athlete, preventing the same athlete from
appearing in both training and holdout partitions. Numeric features are imputed and
standardized; categorical values are one-hot encoded with unknown-value handling. A
histogram gradient-boosted regressor predicts pace, and an Isolation Forest flags unusual
sessions. If the dataset is too small, the pipeline degrades safely to per-athlete median
pace instead of fitting an unreliable model.

## Production extensions

For very large volumes, keep these domain interfaces and replace Pandas processors with
Spark, Polars, Dataflow Beam, or BigQuery SQL implementations. Use Apache Iceberg or Delta
Lake for ACID merges, schema evolution, time travel, and compaction. Connect the emitted
quality and model metrics to the provider-native monitoring stack.

## Test

```bash
pytest -q
```

The tests generate deterministic synthetic running data, exercise the complete pipeline,
and verify temperature conversion, data quality, model scoring, and drift calculations.

## Design note

This is an original refactor inspired by the reference repository’s domain and layering
idea. It does not copy the source implementation.

