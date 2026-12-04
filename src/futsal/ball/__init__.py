"""Ball: detection on the whole video (detect.py) -> two resolutions merged (merge.py) -> parked spare balls
removed (static.py) -> per-camera Kalman track (kalman.py) -> pitch metres and the one path across cameras
(pitch.py, choice.py). run.py chains them per video with a cache."""
