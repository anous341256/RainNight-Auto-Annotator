from __future__ import annotations

import datetime as dt
import os
import xml.etree.ElementTree as ET
from collections import defaultdict

from annotators.yolo_tracker import Detection


def _indent(elem: ET.Element, level: int = 0) -> None:
    pad = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = pad + "  "
        for child in elem:
            _indent(child, level + 1)
        if not child.tail or not child.tail.strip():
            child.tail = pad
    if level and (not elem.tail or not elem.tail.strip()):
        elem.tail = pad


def _add_box(track: ET.Element, detection: Detection | None, frame: int, outside: bool) -> None:
    if detection:
        x1, y1, x2, y2 = detection.bbox
        confidence = f"{detection.confidence:.4f}"
    else:
        x1 = y1 = x2 = y2 = 0.0
        confidence = "0.0000"

    box = ET.SubElement(
        track,
        "box",
        {
            "frame": str(frame),
            "outside": "1" if outside else "0",
            "occluded": "0",
            "keyframe": "1",
            "xtl": f"{x1:.2f}",
            "ytl": f"{y1:.2f}",
            "xbr": f"{x2:.2f}",
            "ybr": f"{y2:.2f}",
            "z_order": "0",
        },
    )
    attr = ET.SubElement(box, "attribute", {"name": "confidence"})
    attr.text = confidence


def write_cvat_xml(
    output_path: str,
    video_path: str,
    video_meta: dict[str, float | int],
    detections: list[Detection],
    labels: list[str],
) -> None:
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"

    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    frame_count = int(video_meta["frame_count"])
    ET.SubElement(task, "id").text = "0"
    ET.SubElement(task, "name").text = os.path.basename(video_path)
    ET.SubElement(task, "size").text = str(frame_count)
    ET.SubElement(task, "mode").text = "interpolation"
    ET.SubElement(task, "overlap").text = "0"
    ET.SubElement(task, "bugtracker")
    ET.SubElement(task, "created").text = dt.datetime.now().isoformat()
    ET.SubElement(task, "updated").text = dt.datetime.now().isoformat()
    ET.SubElement(task, "subset").text = "default"
    ET.SubElement(task, "start_frame").text = "0"
    ET.SubElement(task, "stop_frame").text = str(max(frame_count - 1, 0))
    ET.SubElement(task, "frame_filter")

    segments = ET.SubElement(task, "segments")
    segment = ET.SubElement(segments, "segment")
    ET.SubElement(segment, "id").text = "0"
    ET.SubElement(segment, "start").text = "0"
    ET.SubElement(segment, "stop").text = str(max(frame_count - 1, 0))
    ET.SubElement(segment, "url").text = ""

    owner = ET.SubElement(task, "owner")
    ET.SubElement(owner, "username").text = "auto"
    ET.SubElement(owner, "email").text = ""
    ET.SubElement(task, "assignee")

    labels_el = ET.SubElement(task, "labels")
    for label_name in labels:
        label = ET.SubElement(labels_el, "label")
        ET.SubElement(label, "name").text = label_name
        ET.SubElement(label, "color").text = "#00ccff"
        ET.SubElement(label, "type").text = "any"
        attrs = ET.SubElement(label, "attributes")
        attr = ET.SubElement(attrs, "attribute")
        ET.SubElement(attr, "name").text = "confidence"
        ET.SubElement(attr, "mutable").text = "true"
        ET.SubElement(attr, "input_type").text = "text"
        ET.SubElement(attr, "default_value").text = ""
        ET.SubElement(attr, "values").text = ""

    original_size = ET.SubElement(task, "original_size")
    ET.SubElement(original_size, "width").text = str(int(video_meta["width"]))
    ET.SubElement(original_size, "height").text = str(int(video_meta["height"]))
    ET.SubElement(meta, "dumped").text = dt.datetime.now().isoformat()

    grouped: dict[tuple[str, int], list[Detection]] = defaultdict(list)
    for detection in detections:
        grouped[(detection.label, detection.track_id)].append(detection)

    for cvat_id, ((label, _track_id), items) in enumerate(sorted(grouped.items())):
        track = ET.SubElement(root, "track", {"id": str(cvat_id), "label": label, "source": "auto"})
        items = sorted(items, key=lambda item: item.frame)
        for detection in items:
            _add_box(track, detection, detection.frame, outside=False)
        last_frame = items[-1].frame if items else None
        if last_frame is not None and last_frame + 1 < frame_count:
            _add_box(track, items[-1], last_frame + 1, outside=True)

    _indent(root)
    ET.ElementTree(root).write(output_path, encoding="utf-8", xml_declaration=True)
