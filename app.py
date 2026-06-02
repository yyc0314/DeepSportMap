"""DeepSportMap interactive UI (Streamlit).

Loads pre-rendered clip data from prerendered/SNGS-XXX/ and lets the
user scrub through frames, viewing the broadcast and the synchronized
2D tactical minimap side-by-side.

Pre-rendered data must exist (run scripts/prerender_clip.py first).

Run:
    conda activate pnlcalib
    streamlit run app.py
"""
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

# Make src.* importable
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.minimap.pitch_template import draw_pitch, draw_player
from src.clustering.team_color import TEAM_DRAW_COLORS


PRERENDER_ROOT = Path("prerendered")


# ----------- Data loaders (cached) -----------

@st.cache_data
def list_clips():
    """Return clip names that have prerendered JSON ready."""
    if not PRERENDER_ROOT.exists():
        return []
    return sorted([p.name for p in PRERENDER_ROOT.glob("SNGS-*") if p.is_dir()
                   and (p / "frames.json").exists()])


@st.cache_data
def load_clip_data(clip_name):
    """Load both frames.json and clip_meta.json for a clip."""
    clip_dir = PRERENDER_ROOT / clip_name
    with open(clip_dir / "frames.json", "r", encoding="utf-8") as f:
        frames = json.load(f)
    with open(clip_dir / "clip_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return frames, meta


@st.cache_data
def get_player_list(clip_name, min_frames=50):
    """Aggregate detections by (team_id, jersey) so the same player isn't
    listed multiple times when ByteTrack assigns several track_ids.

    Returns:
        list of {team_id, jersey, role, track_ids, num_frames} sorted by
        team then jersey. Referees and jersey-less / very transient
        detections are filtered out.
    """
    frames, _ = load_clip_data(clip_name)
    groups = defaultdict(lambda: {
        "track_ids": set(), "roles": Counter(), "frame_count": 0,
    })
    for fd in frames.values():
        for d in fd["detections"]:
            if d.get("role") == "referee":
                continue
            jersey = d.get("jersey")
            if not jersey:
                continue   # skip detections without a jersey label
            key = (d.get("team_id"), jersey)
            groups[key]["track_ids"].add(d["track_id"])
            groups[key]["roles"][d.get("role", "unknown")] += 1
            groups[key]["frame_count"] += 1

    players = []
    for (team_id, jersey), info in groups.items():
        if info["frame_count"] < min_frames:
            continue   # drop transient / noise detections
        role = info["roles"].most_common(1)[0][0]
        players.append({
            "team_id":     team_id,
            "jersey":      jersey,
            "role":        role,
            "track_ids":   sorted(info["track_ids"]),
            "num_frames":  info["frame_count"],
        })

    def sort_key(p):
        team = p["team_id"] if p["team_id"] is not None else 99
        try:
            j = int(p["jersey"])
        except (TypeError, ValueError):
            j = 999
        return (team, j)
    players.sort(key=sort_key)
    return players


# ----------- Rendering -----------

def render_minimap(detections, selected_ids=None):
    """Draw minimap with team-colored player dots. Referees are hidden.

    Selected players are drawn with a larger radius + white outline so they
    pop visually.
    """
    selected_ids = selected_ids or set()
    canvas = draw_pitch()
    for d in detections:
        if d.get("role") == "referee":
            continue
        if d.get("pitch_xy") is None:
            continue
        X, Y = d["pitch_xy"]
        color = TEAM_DRAW_COLORS.get(d.get("team_id"), TEAM_DRAW_COLORS[None])
        is_selected = d["track_id"] in selected_ids
        radius = 8 if is_selected else 5
        draw_player(canvas, X, Y, color=color, radius=radius)
        if is_selected:
            # White ring overlay for emphasis.
            from src.minimap.pitch_template import world_to_pixel
            px, py = world_to_pixel(X, Y)
            cv2.circle(canvas, (px, py), radius + 2, (255, 255, 255), 2)
    # OpenCV is BGR; Streamlit expects RGB.
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def load_broadcast_frame(meta, frame_idx):
    """Load the broadcast jpg for the given frame index. Returns RGB array."""
    img_path = Path(meta["image_dir"]) / meta["image_pattern"].format(frame_idx)
    if not img_path.exists():
        return None
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ----------- UI -----------

def main():
    st.set_page_config(
        page_title="DeepSportMap",
        page_icon="⚽",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("⚽ DeepSportMap")
    st.caption("Open-source 2D tactical minimap from broadcast soccer video — "
               "designed for amateur, university, and grassroots-tier matches.")

    # ---- Sidebar: clip picker + clip summary ----
    clips = list_clips()
    if not clips:
        st.error(
            "No prerendered clips found. Run `python scripts/prerender_clip.py "
            "SNGS-119 SNGS-147 SNGS-148` first."
        )
        return

    clip_name = st.sidebar.selectbox("Select clip", clips)
    frames, meta = load_clip_data(clip_name)

    st.sidebar.markdown("### Clip summary")
    if meta.get("median_error_m") is not None:
        st.sidebar.metric("Median position error",
                          f"{meta['median_error_m']:.2f} m")
    st.sidebar.caption(f"Frames: {meta['num_frames']}")
    st.sidebar.caption(f"Frames with no pred: {meta['no_pred_frames']}  "
                       f"({100 * meta['no_pred_frames'] / meta['num_frames']:.1f}%)")
    st.sidebar.caption(f"Matched pairs: {meta['matched_pairs']}")

    # ---- Player selector (sidebar, multiselect) ----
    players = get_player_list(clip_name)
    team_emoji = {0: "🔴", 1: "🔵", None: "❓"}
    label_to_player = {}
    for p in players:
        label = f"{team_emoji[p['team_id']]} #{p['jersey']}"
        if p["role"] == "goalkeeper":
            label += " (GK)"
        label_to_player[label] = p

    st.sidebar.markdown("### Highlight players")
    chosen_labels = st.sidebar.multiselect(
        "Pick one or more to emphasize on the minimap",
        options=list(label_to_player.keys()),
        default=[],
        label_visibility="collapsed",
    )
    selected_ids = set()
    for lbl in chosen_labels:
        selected_ids.update(label_to_player[lbl]["track_ids"])

    # ---- Two tabs: interactive scrubbing vs smooth pre-rendered playback ----
    tab_interactive, tab_video = st.tabs(["🔍 Interactive", "▶ Smooth Playback"])

    with tab_interactive:
        frame_indices = sorted([int(k) for k in frames.keys()])
        min_f, max_f = min(frame_indices), max(frame_indices)

        # Reset playback state when clip changes.
        if st.session_state.get("current_clip") != clip_name:
            st.session_state.current_clip = clip_name
            st.session_state.play_pos = min_f
            st.session_state.playing = False
        st.session_state.setdefault("play_pos", min_f)
        st.session_state.setdefault("playing", False)

        slider_val = st.slider(
            "Frame",
            min_value=min_f, max_value=max_f,
            value=st.session_state.play_pos,
            help=f"{meta['num_frames']} frames at {meta['frame_rate']} fps "
                 f"({meta['num_frames'] / meta['frame_rate']:.1f}s)",
        )
        if slider_val != st.session_state.play_pos:
            st.session_state.play_pos = slider_val

        ctrl_cols = st.columns([1, 1, 1, 1, 4])
        with ctrl_cols[0]:
            if st.button("⏮", help="Previous frame", width="stretch"):
                st.session_state.play_pos = max(min_f, st.session_state.play_pos - 1)
                st.rerun()
        with ctrl_cols[1]:
            play_label = "⏸ Pause" if st.session_state.playing else "▶ Play"
            if st.button(play_label, width="stretch"):
                st.session_state.playing = not st.session_state.playing
                st.rerun()
        with ctrl_cols[2]:
            if st.button("⏭", help="Next frame", width="stretch"):
                st.session_state.play_pos = min(max_f, st.session_state.play_pos + 1)
                st.rerun()
        with ctrl_cols[3]:
            step = st.select_slider("Step (frames/tick)",
                                    options=[1, 2, 5, 10, 25],
                                    value=5,
                                    label_visibility="collapsed")

        frame_idx = st.session_state.play_pos
        frame_data = frames.get(str(frame_idx))
        if frame_data is None:
            st.warning(f"No data for frame {frame_idx}")
            return

        left_col, right_col = st.columns([2, 1])
        with left_col:
            st.markdown("#### Broadcast")
            img = load_broadcast_frame(meta, frame_idx)
            if img is not None:
                st.image(img, width="stretch")
            else:
                st.warning("Broadcast frame image not found.")
        with right_col:
            st.markdown("#### Minimap")
            mini = render_minimap(frame_data["detections"], selected_ids=selected_ids)
            st.image(mini, width="stretch")

            st.markdown("#### This frame")
            n_players = sum(1 for d in frame_data["detections"]
                            if d.get("role") != "referee")
            st.write(f"**Players detected:** {n_players}")
            if frame_data.get("frame_metric"):
                fm = frame_data["frame_metric"]
                st.write(f"**Matched vs GT:** {fm['matched']} / {fm['gt_total']}")
                if fm.get("median_err") is not None:
                    st.write(f"**Frame median error:** {fm['median_err']:.2f} m")
            st.write(f"**Calibration:** "
                     + ("✓ OK" if frame_data["calibration_ok"] else "✗ Failed"))

        # Auto-advance per rerun if playing (step frames per tick).
        # NOTE: this still runs when user is viewing the video tab, which
        # is harmless (slider stays in sync; no visible effect on video tab).
        if st.session_state.playing:
            if st.session_state.play_pos < max_f:
                time.sleep(0.05)
                st.session_state.play_pos = min(max_f, st.session_state.play_pos + step)
                st.rerun()
            else:
                st.session_state.playing = False
                st.rerun()

    with tab_video:
        st.caption("Pre-rendered side-by-side video. Smooth native HTML5 playback. "
                   "Interactive controls (player select, scrub, frame metrics) "
                   "are not available here -- use the Interactive tab for that.")
        video_path = PRERENDER_ROOT / clip_name / "playback.mp4"
        if video_path.exists():
            st.video(str(video_path))
        else:
            st.warning(
                f"No `playback.mp4` found for **{clip_name}**.\n\n"
                f"Generate it with:\n"
                f"```\npython scripts/prerender_video.py {clip_name}\n```"
            )


if __name__ == "__main__":
    main()
