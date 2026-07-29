from __future__ import annotations

import hashlib
import io
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import pandas as pd

from .config import Provider, Settings
from .contracts import DatasetRef


class ObjectStore(ABC):
    @abstractmethod
    def put_bytes(self, key: str, payload: bytes) -> None: ...

    @abstractmethod
    def get_bytes(self, key: str) -> bytes: ...

    @abstractmethod
    def exists(self, key: str) -> bool: ...

    def write_frame(self, ref: DatasetRef, frame: pd.DataFrame) -> None:
        self.put_bytes(ref.key, frame.to_csv(index=False).encode())

    def read_frame(self, ref: DatasetRef) -> pd.DataFrame:
        return pd.read_csv(io.BytesIO(self.get_bytes(ref.key)))

    def write_json(self, key: str, payload: dict[str, Any]) -> None:
        self.put_bytes(key, json.dumps(payload, indent=2, default=str).encode())

    def fingerprint(self, key: str) -> str:
        return hashlib.sha256(self.get_bytes(key)).hexdigest()


class LocalObjectStore(ObjectStore):
    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        return self.root / key

    def put_bytes(self, key: str, payload: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_bytes(payload)
        temp.replace(path)

    def get_bytes(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).exists()


class S3ObjectStore(ObjectStore):
    def __init__(self, bucket: str, prefix: str) -> None:
        try:
            import boto3
        except ImportError as exc:
            raise RuntimeError("Install the 'aws' extra: pip install .[aws]") from exc
        self.client = boto3.client("s3")
        self.bucket, self.prefix = bucket, prefix.strip("/")

    def _key(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def put_bytes(self, key: str, payload: bytes) -> None:
        self.client.put_object(Bucket=self.bucket, Key=self._key(key), Body=payload)

    def get_bytes(self, key: str) -> bytes:
        return self.client.get_object(Bucket=self.bucket, Key=self._key(key))["Body"].read()

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=self._key(key))
            return True
        except self.client.exceptions.ClientError:
            return False


class AzureBlobObjectStore(ObjectStore):
    def __init__(self, account_url: str, container: str, prefix: str) -> None:
        try:
            from azure.identity import DefaultAzureCredential
            from azure.storage.blob import BlobServiceClient
        except ImportError as exc:
            raise RuntimeError("Install the 'azure' extra: pip install .[azure]") from exc
        service = BlobServiceClient(account_url, credential=DefaultAzureCredential())
        self.container = service.get_container_client(container)
        self.prefix = prefix.strip("/")

    def _key(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def put_bytes(self, key: str, payload: bytes) -> None:
        self.container.upload_blob(self._key(key), payload, overwrite=True)

    def get_bytes(self, key: str) -> bytes:
        return self.container.download_blob(self._key(key)).readall()

    def exists(self, key: str) -> bool:
        return self.container.get_blob_client(self._key(key)).exists()


class GCSObjectStore(ObjectStore):
    def __init__(self, bucket: str, prefix: str) -> None:
        try:
            from google.cloud import storage
        except ImportError as exc:
            raise RuntimeError("Install the 'gcp' extra: pip install .[gcp]") from exc
        self.bucket = storage.Client().bucket(bucket)
        self.prefix = prefix.strip("/")

    def _key(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def put_bytes(self, key: str, payload: bytes) -> None:
        self.bucket.blob(self._key(key)).upload_from_string(payload)

    def get_bytes(self, key: str) -> bytes:
        return self.bucket.blob(self._key(key)).download_as_bytes()

    def exists(self, key: str) -> bool:
        return self.bucket.blob(self._key(key)).exists()


def build_store(settings: Settings) -> ObjectStore:
    match settings.provider:
        case Provider.LOCAL:
            return LocalObjectStore(settings.data_root)
        case Provider.AWS:
            return S3ObjectStore(settings.cloud.bucket_or_container, settings.cloud.prefix)
        case Provider.AZURE:
            return AzureBlobObjectStore(
                settings.cloud.azure_account_url,
                settings.cloud.bucket_or_container,
                settings.cloud.prefix,
            )
        case Provider.GCP:
            return GCSObjectStore(settings.cloud.bucket_or_container, settings.cloud.prefix)
    raise ValueError(f"Unsupported provider: {settings.provider}")

