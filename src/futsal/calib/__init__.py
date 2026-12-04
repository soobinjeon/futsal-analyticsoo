"""Court calibration: pixels -> court metres.

Per-match calibration (two homographies per camera, H_near / H_far, the whole match followed over time) lives in
futsal.paths.MATCHES/<match>/. Core: court.py (court spec, centre-spot coordinates), core.py (match folders,
clicks, half-court solve), refine.py (white-line fit), track.py (whole-match propagation), court_map.py (pixel ->
court). Automatic start: auto_init.py, keypoint_init.py, seg_init.py, court_seg.py, service.py, auto_match.py.
Interactive / checking tools: calibrate.py (GUI clicks), view_calib.py, plot_players.py, topdown.py.
nearfar.py adapts all of this to the pipeline (futsal.geometry.homography.Calibration, our pitch coordinates).
"""
