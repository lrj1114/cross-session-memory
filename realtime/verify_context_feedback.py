"""Read-only checks against the 301-track release, outside the mapping pipeline.

Match detector + source frame + pixel box so a fresh detector pass can assign
different track numbers. Report ambiguous/retired views instead of guessing
the closest track in the current map.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from verify_asset_feedback import RUNS, key, observation_owners, read


def verify(baseline, run):
    old = {t["track_id"]: t for t in read(baseline, "tracks")}
    session = read(run, "runtime")["session_id"]
    if len(old) != 301 or session != read(baseline, "runtime")["session_id"]:
        raise ValueError("Expected the 301-track baseline and the same recording")
    tracks, owners = observation_owners(run)
    records = {}

    def evidence(tid):
        row = old[tid]
        views = row["observations"]
        hits = Counter()
        for obs in views:
            found = owners[key(row, obs)[1:]]
            if len(found) > 1:
                raise ValueError(f"Repeated source observation on #{tid}, f{obs['frame_idx']}")
            hits.update(found)
        records[tid] = dict(
            old_class=row["class_name"],
            old_frame=row["best_frame"],
            observations=len(views),
            retained=dict(hits),
            excluded=len(views) - sum(hits.values()),
            outcomes=[
                {"owner": i, "class": tracks[i]["class_name"], "frame": tracks[i]["best_frame"]} for i in hits
            ],
        )
        return set(hits)

    def combined(label, ids):
        matches = [evidence(i) for i in ids]
        if any(len(m) != 1 for m in matches) or len(set.union(*matches)) != 1:
            raise ValueError(f"{label} was not consolidated: {list(zip(ids, matches))}")
        tid = next(iter(matches[0]))
        if tracks[tid]["class_name"] != label:
            raise ValueError(f"Unexpected class of #{tid}")
        return tid

    rail = combined("railing", [1164, 1140, 1137, 1189, 1139])
    sign = combined("sign", [1155, 1154])
    other_sign = combined("sign", [1062, 1060])
    cabinet = combined("fire_cabinet", [1094, 1151])
    if sign == other_sign:
        raise ValueError("Two different signs were combined")
    location = tracks[other_sign].get("panel_location", {})
    if len(location.get("visits", [])) < 2 or tracks[other_sign]["position_m"] != location["center_m"]:
        raise ValueError("Separate approaches did not contribute to the sign location")
    bin_id = combined("trash_can", [1162])
    combined("pillar", [1191])
    combined("tree", [1119])
    combined("tree", [1156])
    geometry = tracks[rail].get("railing_geometry", {})
    if (
        geometry.get("blocker_id") != bin_id
        or not geometry.get("blocked_frames")
        or len(tracks[rail].get("railing_sections", [])) != 2
        or not any(
            len(v.get("component_boxes", [])) == 2 and v["frame_idx"] == tracks[rail]["best_frame"]
            for v in tracks[rail].get("instance_views", [])
        )
    ):
        raise ValueError("Rail sections must preserve the intervening bin and both visible boxes")
    parent = tracks[cabinet]
    views = parent["asset_evidence"]["upper_views"]
    if not any(
        v["frame_idx"] == old[1094]["best_frame"] and v["box"] == old[1094]["best_box"] for v in views
    ):
        raise ValueError("Missing link to the partially visible cabinet image")
    if (
        parent["matched_entity_id"] != old[1151]["matched_entity_id"]
        or parent["best_frame"] != old[1151]["best_frame"]
        or parent["asset_evidence"]["occlusion_candidate"]
    ):
        raise ValueError("Partial views changed a clear cabinet's identity, best view or event state")
    # Another cabinet is visible in the same original frame and has its own
    # series of clear observations. Never solve the partial match by proximity.
    if not evidence(1121).isdisjoint({cabinet}) or not records[1121]["retained"]:
        raise ValueError("Lost separate cabinet")
    for source in [1172, 1136]:
        if any(tracks[i]["class_name"] == "railing" for i in evidence(source)):
            raise ValueError(f"Unresolved railing observation on #{source}")
    if any(
        tracks[i]["best_frame"] == old[1186]["best_frame"] and tracks[i]["best_box"] == old[1186]["best_box"]
        for i in evidence(1186)
    ):
        raise ValueError("Misaligned crop still used as representative")
    return dict(
        session=session,
        run=run.name,
        objects=len(tracks),
        railing=rail,
        gap_m=geometry["gap_m"],
        common_views=len(geometry["frames"]),
        blocked_views=len(geometry["blocked_frames"]),
        signs=[sign, other_sign],
        panel_location=location,
        cabinet=cabinet,
        upper_views=views,
        feedback=records,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=RUNS / "full-0827-v41-assets")
    parser.add_argument("--run", type=Path, default=RUNS / "full-0827-v41-views")
    print(json.dumps(verify(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
