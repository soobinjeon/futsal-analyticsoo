"""Player tracking on the pitch.

Box-level tracker v2 (run.build_tracks(ids="v2"), the default whenever every camera has ReID embeddings;
ids="v2gta" swaps the closed-set linker for the open-set one):
    boxes.py        Detections -> CamBoxes per camera on the common frame grid; teams from upper-body colour
    align.py        cross-camera self-alignment from players seen by both cameras
    tracklets.py    pure per-camera tracklets, then cross-view pairing
    identity.py     team vote, covariances, cannot-links, clean-crop appearance, gap filling for the linkers
    link_closed.py  closed-set identities (5 + 1 slots per team, one MILP; windowed and chained for a full match)
    slot_guards.py  guards around the closed set (parked people, team flips, ReID vetoes, post checks)
    sources.py      ids="v2gta": long pure fused tracklets
    link_gta.py     ids="v2gta": open-set agglomerative linking of those tracklets
    refine.py       covariance-aware RTS smoothing of the final positions (analytics only)
    run.py          match-level assembly: per-camera pixel detections -> one TrackSet
Older foot-point trackers (ids="appearance" / "motion"): fusion.py + pitch_tracker.py.
"""
