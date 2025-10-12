def parse_yolo_results(results):
    parsed = []
    for r in results:
        for box in r.boxes:
            xyxy = box.xyxy[0].tolist()
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            parsed.append({
                "class": r.names[cls],
                "confidence": round(conf, 3),
                "bbox": {
                    "x_min": xyxy[0],
                    "y_min": xyxy[1],
                    "x_max": xyxy[2],
                    "y_max": xyxy[3]
                }
            })
    return parsed
