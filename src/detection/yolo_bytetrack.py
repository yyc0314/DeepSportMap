from ultralytics import YOLO

_model = None
def get_model():
    global _model
    if _model is None:
        _model = YOLO('yolov8m.pt')
    return _model

def detect_and_track(frame,conf=0.3): 
    model = get_model()
    results = model.track(frame,classes=[0],conf=conf,persist=True,tracker='bytetrack.yaml',verbose=False)
    boxes = results[0].boxes

    if boxes.id is None:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    ids = boxes.id.cpu().numpy()
    confs = boxes.conf.cpu().numpy()

    out = []
    for box,tid,c in zip(xyxy,ids,confs):
        out.append({
            'track_id': int(tid),
            'bbox': box.tolist(),
            'conf': float(c),
        })
    return out
