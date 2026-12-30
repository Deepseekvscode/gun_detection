# Compressed evaluation evidence

This version is prepared for browser upload to GitHub. Six large prediction or log files are stored with lossless gzip compression. No prediction, metric, training log entry, chart, source script, or report content has been removed from the earlier prepared submission. Compression only changes how the large evidence files are stored.

The outer ZIP is the delivery format. Extract that ZIP before uploading, but **leave the six `.gz` files compressed** inside the repository.

## Files stored with compression

Sizes below are approximate decimal megabytes (1 MB = 1,000,000 bytes).

| Evidence | Original size | Compressed size |
| --- | ---: | ---: |
| SSDLite320 final-test predictions | 5.85 MB | 1.38 MB |
| YOLO11n final-test predictions | 1.20 MB | 0.17 MB |
| Native YOLO11n final-test export | 1.34 MB | 0.19 MB |
| SSDLite320 validation predictions | 20.14 MB | 5.47 MB |
| Native YOLO11n validation predictions | 8.45 MB | 0.83 MB |
| YOLO11n training log | 1.76 MB | 0.19 MB |

The [compression manifest](provenance/compressed_files.json) lists every original path, compressed path, byte count, and SHA-256 hash. Each compressed file was decompressed and checked against the exact original bytes during packaging. The [copied-file record](provenance/copied_files.json) also identifies which original evidence files are now stored as gzip.

## Verify the final scores

The saved-results verifier reads plain JSON or gzip automatically:

```bash
python -m pip install -r requirements-evaluation.txt
python scripts/verify_saved_results.py
```

It uses the selected final evaluation, `COCO_Standard_Test_20261216_110516`. The [verification record for this package](provenance/web_upload_verification.json) reports the checks made directly from the compressed predictions. No new training or inference is required.

## Restore plain files locally, if needed

The original evaluation scripts are preserved unchanged. If an older script expects a plain JSON file, or if you want to read the full original log, run this optional helper from the repository root:

```bash
python scripts/restore_compressed_evidence.py --dry-run
python scripts/restore_compressed_evidence.py
```

The helper uses Python's standard library, checks the stored and decompressed hashes, and restores the original filenames without replacing different existing files. It retains the compressed copies. The restored large files are excluded from Git by `.gitignore`.

Restoration is optional. It is not needed for GitHub submission or the saved-results verification command.
