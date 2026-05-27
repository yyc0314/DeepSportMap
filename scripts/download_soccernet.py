"""Download SoccerNet game videos to C:/Dev/SoccerNet/.

Usage:
    conda activate pnlcalib
    pip install SoccerNet
    python scripts/download_soccernet.py

The "s0cc3rn3t" password unlocks the public LQ tier (224p previews,
labels, and some derived data). Full HQ 720p/1080p videos require
signing the NDA on https://www.soccer-net.org/.
"""
from SoccerNet.Downloader import SoccerNetDownloader

LOCAL_DIR = "C:/Dev/SoccerNet"
PASSWORD = "s0cc3rn3t"

dl = SoccerNetDownloader(LocalDirectory=LOCAL_DIR)
dl.password = PASSWORD

# NDA-signed password "s0cc3rn3t" unlocks HQ. Pick resolution:
FILES = ["1_720p.mkv", "2_720p.mkv"]
# FILES = ["1_224p.mkv", "2_224p.mkv"]   # LQ fallback if 720p too slow
# FILES = ["1.mkv", "2.mkv"]              # full-resolution original

# Only download the test split (smaller subset, faster)
dl.downloadGames(files=FILES, split=["test"])

print(f"Done. Videos saved under {LOCAL_DIR}/")
