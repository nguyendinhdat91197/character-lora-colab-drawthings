"""Kaggle API runner using kagglesdk Bearer auth ($KAGGLE_API_TOKEN).

Supports:
  - check:          Verify Kaggle API token & print GPU quota statistics
  - upload-dataset: Upload a local folder (LoRA + prompts) as a private Kaggle Dataset
  - push-kernel:    Push & run notebooks/Kaggle_2xT4_SDXL_FLUX_Batch.ipynb on Kaggle 2xT4
  - status:         Check kernel execution status & stream logs
  - download:       Download kernel output ZIP to a local directory
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests


def _get_client():
    from kagglesdk import KaggleClient

    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if not token:
        raise RuntimeError("KAGGLE_API_TOKEN chưa được thiết lập trong môi trường.")
    return KaggleClient(api_token=token)


def cmd_check() -> None:
    from kagglesdk.kernels.types.kernels_api_service import ApiGetAcceleratorQuotaStatisticsRequest

    with _get_client() as client:
        quota = client.kernels.kernels_api_client.get_accelerator_quota_statistics(
            ApiGetAcceleratorQuotaStatisticsRequest()
        )
        print("Kaggle API Auth: OK")
        print(quota)


def _upload_file_to_kaggle_blob(client, file_path: Path) -> str:
    from kagglesdk.blobs.types.blob_api_service import ApiBlobType, ApiStartBlobUploadRequest

    stat = file_path.stat()
    req = ApiStartBlobUploadRequest()
    req.type = ApiBlobType.DATASET
    req.name = file_path.name
    req.content_length = stat.st_size
    req.last_modified_epoch_seconds = int(stat.st_mtime)

    resp = client.blobs.blob_api_client.start_blob_upload(req)
    upload_url = resp.create_url
    token = resp.token

    print(f"Uploading {file_path.name} ({stat.st_size / 1024**2:.1f} MB)...", flush=True)
    with file_path.open("rb") as fh:
        put_resp = requests.put(
            upload_url,
            data=fh,
            headers={"Content-Length": str(stat.st_size)},
            timeout=1800,
        )
        put_resp.raise_for_status()
    return token


def cmd_upload_dataset(
    *,
    folder: Path,
    owner: str,
    slug: str,
    title: str,
    is_private: bool = True,
) -> None:
    from kagglesdk.datasets.types.dataset_api_service import (
        ApiCreateDatasetRequest,
        ApiCreateDatasetVersionRequest,
        ApiDatasetNewFile,
        ApiGetDatasetStatusRequest,
    )

    files = sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith("."))
    if not files:
        raise ValueError(f"Thư mục rỗng: {folder}")

    with _get_client() as client:
        uploaded: list[ApiDatasetNewFile] = []
        for f in files:
            tok = _upload_file_to_kaggle_blob(client, f)
            item = ApiDatasetNewFile()
            item.token = tok
            uploaded.append(item)

        exists = False
        try:
            st_req = ApiGetDatasetStatusRequest()
            st_req.owner_slug = owner
            st_req.dataset_slug = slug
            client.datasets.dataset_api_client.get_dataset_status(st_req)
            exists = True
        except Exception:
            exists = False

        if exists:
            req = ApiCreateDatasetVersionRequest()
            req.owner_slug = owner
            req.dataset_slug = slug
            req.version_notes = "Updated LoRA and prompt pack"
            req.files = uploaded
            resp = client.datasets.dataset_api_client.create_dataset_version(req)
            print("Dataset version updated:", resp)
        else:
            req = ApiCreateDatasetRequest()
            req.owner_slug = owner
            req.slug = slug
            req.title = title
            req.license_name = "CC0-1.0"
            req.is_private = is_private
            req.files = uploaded
            resp = client.datasets.dataset_api_client.create_dataset(req)
            print("Dataset created:", resp)


def cmd_push_kernel(
    *,
    notebook_path: Path,
    owner: str,
    slug: str,
    title: str,
    dataset_sources: list[str],
    machine_shape: str = "NvidiaTeslaT4",
    is_private: bool = True,
) -> None:
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType

    nb_data = json.loads(notebook_path.read_text(encoding="utf-8"))
    for cell in nb_data.get("cells", []):
        if cell.get("cell_type") == "code" and "outputs" in cell:
            cell["outputs"] = []
        if isinstance(cell.get("source"), list):
            cell["source"] = "".join(cell["source"])
    nb_text = json.dumps(nb_data)
    req = ApiSaveKernelRequest()
    req.slug = f"{owner}/{slug}"
    req.new_title = title
    req.text = nb_text
    req.language = "python"
    req.kernel_type = "notebook"
    req.dataset_data_sources = dataset_sources
    req.is_private = is_private
    req.enable_gpu = True
    req.enable_internet = True
    req.machine_shape = machine_shape
    req.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL

    with _get_client() as client:
        resp = client.kernels.kernels_api_client.save_kernel(req)
        print("Kernel pushed & queued:", resp)


def cmd_status(*, owner: str, slug: str, wait: bool = False, poll_sec: int = 20) -> None:
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest

    with _get_client() as client:
        while True:
            req = ApiGetKernelSessionStatusRequest()
            req.user_name = owner
            req.kernel_slug = slug
            resp = client.kernels.kernels_api_client.get_kernel_session_status(req)
            status_str = str(resp.status)
            msg = getattr(resp, "failure_message", "") or ""
            print(f"[{time.strftime('%H:%M:%S')}] {owner}/{slug}: {status_str} {msg}", flush=True)
            if not wait or any(k in status_str.upper() for k in ("COMPLETE", "ERROR", "CANCEL")):
                break
            time.sleep(poll_sec)


def cmd_download(*, owner: str, slug: str, out_dir: Path) -> None:
    from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputZipRequest

    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{slug}_output.zip"
    req = ApiDownloadKernelOutputZipRequest()
    req.user_name = owner
    req.kernel_slug = slug

    with _get_client() as client:
        dl = client.kernels.kernels_api_client.download_kernel_output_zip(req)
        with zip_path.open("wb") as fh:
            for chunk in dl.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
    print(f"Downloaded Kaggle output -> {zip_path} ({zip_path.stat().st_size / 1024**2:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaggle 2xT4 Hybrid Batch Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check")

    p_up = sub.add_parser("upload-dataset")
    p_up.add_argument("--folder", type=Path, required=True)
    p_up.add_argument("--owner", required=True)
    p_up.add_argument("--slug", required=True)
    p_up.add_argument("--title", required=True)

    p_push = sub.add_parser("push-kernel")
    p_push.add_argument("--notebook", type=Path, required=True)
    p_push.add_argument("--owner", required=True)
    p_push.add_argument("--slug", required=True)
    p_push.add_argument("--title", required=True)
    p_push.add_argument("--dataset", action="append", default=[])
    p_push.add_argument("--machine-shape", default="NvidiaTeslaT4")

    p_st = sub.add_parser("status")
    p_st.add_argument("--owner", required=True)
    p_st.add_argument("--slug", required=True)
    p_st.add_argument("--wait", action="store_true")

    p_dl = sub.add_parser("download")
    p_dl.add_argument("--owner", required=True)
    p_dl.add_argument("--slug", required=True)
    p_dl.add_argument("--out-dir", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "check":
        cmd_check()
    elif args.cmd == "upload-dataset":
        cmd_upload_dataset(folder=args.folder, owner=args.owner, slug=args.slug, title=args.title)
    elif args.cmd == "push-kernel":
        cmd_push_kernel(
            notebook_path=args.notebook,
            owner=args.owner,
            slug=args.slug,
            title=args.title,
            dataset_sources=args.dataset,
            machine_shape=args.machine_shape,
        )
    elif args.cmd == "status":
        cmd_status(owner=args.owner, slug=args.slug, wait=args.wait)
    elif args.cmd == "download":
        cmd_download(owner=args.owner, slug=args.slug, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
