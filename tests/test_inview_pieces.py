"""research/inview/pieces.py: the simple frame-to-frame linker used as a baseline."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "inview"))
import pieces  # noqa: E402


def test_links_only_what_the_boxes_can_tell():
    # two people walk side by side for 5 frames (apart), then their boxes are the same for 5 (one behind the other)
    t = np.repeat(np.arange(10) / 10, 2)
    x = np.array([[100 + 5 * f, 400 + 5 * f] if f < 5 else [300, 300] for f in range(10)], float).reshape(-1)
    box = np.column_stack([x, np.full(20, 100.0), x + 40, np.full(20, 200.0)])
    ids = pieces.frame_links(t, box, None)
    assert len(set(ids[:10:2])) == 1 and len(set(ids[1:10:2])) == 1 and ids[0] != ids[1]      # apart: two tracklets
    assert len(set(ids[10:].tolist())) == 10                                                # the boxes cannot tell: nobody linked
