"""Download SoccerNet evaluation data to C:/Dev/SoccerNet/.

For DeepSportMap we DO NOT need the full broadcast video archive
(downloadGames -> ~2 GB per match). What we need is:

  - SoccerNet-GSR (Game State Reconstruction): short 30s clips with
    per-frame JSON annotations of player (pitch_x, pitch_y, team_id,
    role). This is the end-to-end ground truth for M3+M4. ~5-10 GB
    for the test split.

  - SoccerNet-Calibration: labeled images with pitch keypoints, for
    evaluating M1's homography reprojection error. ~3-5 GB for test.

Usage:
    conda activate pnlcalib
    pip install SoccerNet
    python scripts/download_soccernet.py
"""
from SoccerNet.Downloader import SoccerNetDownloader

LOCAL_DIR = "C:/Dev/SoccerNet"
PASSWORD = "s0cc3rn3t"  # NDA-tier password from soccer-net.org

dl = SoccerNetDownloader(LocalDirectory=LOCAL_DIR)
dl.password = PASSWORD

# --- What we actually want -----------------------------------------------
# Game State Reconstruction (end-to-end pitch-position GT)
# Task name should be "gamestate-2024". If that fails with a 404, the
# API may have renamed it -- check the SoccerNet dev kit README.
dl.downloadDataTask(task="gamestate-2024", split=["test"])

# Calibration (M1 eval). Comment out if disk is tight; do GSR first.
# dl.downloadDataTask(task="calibration-2023", split=["test"])

# --- What NOT to run (this is what blew up the disk last time) -----------
# These pull full 720p broadcasts at ~2 GB per match across hundreds of
# matches. We don't need them for evaluation.
#
#   FILES = ["1_720p.mkv", "2_720p.mkv"]
#   dl.downloadGames(files=FILES, split=["test"])

print(f"Done. Data saved under {LOCAL_DIR}/")
