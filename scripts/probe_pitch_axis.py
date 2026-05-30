"""Click landmarks on messi_sample to see what pitch_xy
the pipeline returns.
Used to diagnose the 'minimap upside-down' bug.

Run:
    conda activate pnlcalib
    python scripts/probe_pitch_axis.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
from src.calibration.pnlcalib_bridge import PnLCalibBridge
from src.projection.homography import image_to_pitch

IMG = r"C:\Dev\SPORTS TECHNOLOGY\PnLCalib\examples\messi_sample.png"

img = cv2.imread(IMG)
if img is None:
    raise SystemExit(f"could not read {IMG}")

H = PnLCalibBridge().get_homography(img)
if H is None:
    raise SystemExit("PnLCalib returned no H for this frame")
print(f"H =\n{H}\n")

def on_click(event, u, v, flags, _):
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    X, Y = image_to_pitch(u, v, H)
    print(f"  clicked (u={u}, v={v})  ->  pitch(X={X:.1f}, Y={Y:.1f}) m")
    cv2.circle(img, (u, v), 5, (0, 255, 255), -1)
    cv2.imshow("click landmarks", img)

cv2.imshow("click landmarks", img)
cv2.setMouseCallback("click landmarks", on_click)
print("Click landmarks. Press q to quit.\n")
while True:
    if cv2.waitKey(0) & 0xFF == ord('q'):
        break
cv2.destroyAllWindows()