# ── DOUX EXPORT CELL ──────────────────────────────────────────────────────────
# Paste this as a new cell at the END of the Roboflow tracking notebook,
# after the cleaned_xy and TEAMS variables are defined.
# It exports a CSV that doux_vision_relay.py reads locally.
# ─────────────────────────────────────────────────────────────────────────────

import csv
from google.colab import files

video_info = sv.VideoInfo.from_video_path(SOURCE_VIDEO_PATH)
FPS = video_info.fps

rows = []

for frame_idx, frame_xy in enumerate(cleaned_xy):
    t = round(frame_idx / FPS, 4)

    # court dimensions: NBA court is 94ft x 50ft
    # normalize to 0-127 for OSC
    COURT_W = 94.0
    COURT_H = 50.0

    row = {"frame": frame_idx, "time": t}

    for player_idx in range(frame_xy.shape[0]):
        x_ft, y_ft = frame_xy[player_idx]
        x_norm = round((x_ft / COURT_W) * 127)
        y_norm = round((y_ft / COURT_H) * 127)
        team = int(TEAMS[player_idx]) if player_idx < len(TEAMS) else -1
        row[f"p{player_idx}_x"]    = max(0, min(127, x_norm))
        row[f"p{player_idx}_y"]    = max(0, min(127, y_norm))
        row[f"p{player_idx}_team"] = team

    rows.append(row)

# write CSV
csv_path = "doux_tracking.csv"
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"Exported {len(rows)} frames → {csv_path}")
files.download(csv_path)