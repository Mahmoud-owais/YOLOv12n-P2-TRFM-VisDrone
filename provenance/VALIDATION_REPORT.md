# Packaging validation report

- Source TRFM hash: PASS; exactly matches the training configuration.
- All 11 model definitions included.
- All 19 epoch-wise CSV logs present and matched to original bytes.
- The original results workbook and included result tables match original bytes, except path-only redaction in the training summary.
- Both validation and test-dev results include 11 configurations representing 19 completed runs.
- All 236 Python source files parsed successfully.
- All public notebook code cells parsed successfully, with no retained execution outputs.
- No original private Google Drive shortcut paths remain in the public archive.
- GPU training, model inference and end-to-end notebook execution: NOT RUN in this environment.
- Best checkpoints: NOT INCLUDED; the original Drive checkpoint folders did not expose the files. Recorded checkpoint hashes remain available in the archived training summary.
- Dataset: NOT INCLUDED; obtain it from VisDrone.
