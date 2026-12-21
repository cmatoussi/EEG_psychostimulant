"""A/B launcher: run extract_braindecode_embeddings.py unmodified against the
braindecode-2.1 era coco-pipe (the dim-red worktree) in ep3.

The pinned-era run_analysis imports coco_pipe.decoding.posthoc, which upstream
removed; extraction never calls it, so it is stubbed here rather than patching
any pinned-era file. Everything else (CLI, loaders, conventions) is the
original script.

Usage (ep3, COCO_PIPE_PATH=/home/mat/projects/coco-pipe-dimred):
  python extract_ab_bd21.py --model luna --condition EO_baseline ... --out-dir ...
"""
import os
import runpy
import sys
import types

sys.path.insert(0, os.environ["COCO_PIPE_PATH"])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import coco_pipe.decoding  # noqa: E402  (ensure parent package is real)

_stub = types.ModuleType("coco_pipe.decoding.posthoc")


def _unavailable(*_a, **_k):
    raise RuntimeError("posthoc metrics are not available in the A/B era")


_stub.posthoc_metrics_from_result = _unavailable
sys.modules["coco_pipe.decoding.posthoc"] = _stub

runpy.run_path(
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "extract_braindecode_embeddings.py"),
    run_name="__main__",
)
