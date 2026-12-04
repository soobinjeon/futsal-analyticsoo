"""Match analysis: videos -> detections -> tracks + ball -> tracks.json / summary.json / events.csv.

match.py    which match a video belongs to: its calibration and the clock offsets between cameras
analyze.py  analyze(): one window of a match, end to end (python -m futsal.pipeline.analyze); the service calls it too
"""
