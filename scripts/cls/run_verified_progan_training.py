#!/usr/bin/env python3
"""Prepare the verified ProGAN archive and run the planned head training."""

import json
import zipfile

from run_full_progan_pipeline import (
    ARCHIVE,
    EXPECTED,
    PARTS,
    STATUS,
    VERIFIED_MARKER,
    make_inner_zip,
    prepare_manifests,
    record,
    train,
)


def main():
    marker = json.loads(VERIFIED_MARKER.read_text())
    expected_files = {f"progan_train.7z.{suffix}": digest for suffix, digest in EXPECTED.items()}
    if marker.get("files") != expected_files:
        raise RuntimeError("download verification marker does not match expected archive hashes")
    if not ARCHIVE.is_file() and any(not (PARTS / name).is_file() for name in expected_files):
        raise RuntimeError("verified archive parts are missing")

    try:
        record("training_pipeline_started")
        archive_verified = ARCHIVE.is_file() and any(
            json.loads(line).get("stage") == "inner_zip_valid"
            and json.loads(line).get("bytes") == ARCHIVE.stat().st_size
            for line in STATUS.read_text().splitlines()
        )
        if archive_verified:
            with zipfile.ZipFile(ARCHIVE) as archive:
                if not archive.namelist():
                    raise RuntimeError("verified ZIP is empty")
            print("stage=reuse_verified_archive", flush=True)
        else:
            print("stage=extract_and_verify_archive", flush=True)
            make_inner_zip()
        print("stage=prepare_manifests", flush=True)
        prepare_manifests()
        print("stage=train_smoke_then_full", flush=True)
        train()
        record("pipeline_complete")
        print("stage=pipeline_complete", flush=True)
    except Exception as error:
        record("training_pipeline_failed", error=repr(error))
        raise


if __name__ == "__main__":
    main()
