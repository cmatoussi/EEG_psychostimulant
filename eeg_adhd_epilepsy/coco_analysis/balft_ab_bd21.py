"""A/B launcher for the balanced-undersample FT sweep against braindecode-2.1 era
coco-pipe (the dim-red worktree) in ep3. Same stub trick as extract_ab_bd21:
run_analysis imports the removed decoding.posthoc, which the FT path never
calls. Runs balanced_ft_sweep.py unmodified.

Usage (ep3, COCO_PIPE_PATH=/home/mat/projects/coco-pipe-dimred):
  python ft_ab_bd21.py --model cbramod --strategy lp_ft --level subject \
      --condition EO_baseline ... --out-dir ...
"""
import os
import runpy
import sys
import types

sys.path.insert(0, os.environ["COCO_PIPE_PATH"])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import coco_pipe.decoding  # noqa: E402

_stub = types.ModuleType("coco_pipe.decoding.posthoc")


def _unavailable(*_a, **_k):
    raise RuntimeError("posthoc metrics are not available in the A/B era")


_stub.posthoc_metrics_from_result = _unavailable
sys.modules["coco_pipe.decoding.posthoc"] = _stub

runpy.run_path(
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "balanced_ft_sweep.py"),
    run_name="__main__",
)
