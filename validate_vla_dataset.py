
import json
import sys
from collections import defaultdict


def audit_vla_dataset(file_path):
    errors = []
    track_history = defaultdict(list)

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            dataset = json.load(file)
    except FileNotFoundError:
        print(f"ERROR: File not found: {file_path}")
        return False
    except json.JSONDecodeError as exc:
        print(f"ERROR: Invalid JSON: {exc}")
        return False

    if not isinstance(dataset, dict):
        print("ERROR: Dataset must be a JSON object.")
        return False

    frames_data = dataset.get("frames", [])
    annotations = dataset.get("annotations", [])
    vocabulary = dataset.get("action_vocabulary", [])

    if not isinstance(frames_data, list):
        errors.append("[Schema Error] 'frames' must be a list.")
        frames_data = []

    if not isinstance(annotations, list):
        errors.append("[Schema Error] 'annotations' must be a list.")
        annotations = []

    if not isinstance(vocabulary, list) or not all(
        isinstance(action, str) for action in vocabulary
    ):
        errors.append(
            "[Schema Error] 'action_vocabulary' must be a list of strings."
        )
        vocabulary = []

    # Validate and index frames.
    frames = {}
    frame_ids = set()

    for frame in frames_data:
        if not isinstance(frame, dict):
            errors.append("[Schema Error] Invalid frame entry.")
            continue

        frame_id = frame.get("id")
        width = frame.get("width")
        height = frame.get("height")
        timestamp = frame.get("timestamp_ms")

        if not isinstance(frame_id, str) or not frame_id:
            errors.append("[Schema Error] Frame has a missing or invalid ID.")
            continue

        if frame_id in frame_ids:
            errors.append(f"[Schema Error] Duplicate frame ID '{frame_id}'.")
            continue

        frame_ids.add(frame_id)

        if (
            not isinstance(width, int)
            or isinstance(width, bool)
            or width <= 0
            or not isinstance(height, int)
            or isinstance(height, bool)
            or height <= 0
        ):
            errors.append(
                f"[Schema Error] Frame '{frame_id}' has invalid dimensions."
            )
            continue

        if (
            not isinstance(timestamp, (int, float))
            or isinstance(timestamp, bool)
            or timestamp < 0
        ):
            errors.append(
                f"[Schema Error] Frame '{frame_id}' has an invalid timestamp."
            )
            continue

        frames[frame_id] = {
            "width": width,
            "height": height,
            "timestamp_ms": timestamp
        }

    valid_actions = set(vocabulary)
    annotation_ids = set()

    # Validate annotations.
    for ann in annotations:
        if not isinstance(ann, dict):
            errors.append("[Schema Error] Invalid annotation entry.")
            continue

        ann_id = ann.get("id")
        frame_id = ann.get("frame_id")
        track_id = ann.get("track_id")
        action = ann.get("action_label")
        bbox = ann.get("bbox")

        if not isinstance(ann_id, str) or not ann_id:
            errors.append("[Schema Error] Annotation has a missing or invalid ID.")
            continue

        if ann_id in annotation_ids:
            errors.append(f"[Schema Error] Duplicate annotation ID '{ann_id}'.")
            continue

        annotation_ids.add(ann_id)

        if frame_id not in frames:
            errors.append(
                f"[Schema Error] Annotation {ann_id}: "
                f"Missing or invalid frame_id '{frame_id}'."
            )
            continue

        if not isinstance(track_id, str) or not track_id:
            errors.append(
                f"[Schema Error] Annotation {ann_id}: Invalid track_id."
            )
            continue

        if action not in valid_actions:
            errors.append(
                f"[Rubric Error] Annotation {ann_id}: "
                f"Invalid action label '{action}'."
            )

        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or any(
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                for value in bbox
            )
        ):
            errors.append(
                f"[Geometry Error] Annotation {ann_id}: "
                f"Bounding box must contain four numeric values."
            )
            continue

        x, y, width, height = bbox

        if width <= 0 or height <= 0:
            errors.append(
                f"[Geometry Error] Annotation {ann_id}: "
                f"Non-positive bounding box dimensions {bbox}."
            )
            continue

        frame = frames[frame_id]

        if (
            x < 0
            or y < 0
            or x + width > frame["width"]
            or y + height > frame["height"]
        ):
            errors.append(
                f"[Boundary Error] Annotation {ann_id}: "
                f"Bounding box exceeds frame boundaries "
                f"({frame['width']}x{frame['height']})."
            )

        track_history[track_id].append(
            (frame["timestamp_ms"], ann_id, bbox)
        )

    # Check temporal tracking consistency.
    for track_id, records in track_history.items():
        records.sort(key=lambda item: item[0])

        for i in range(1, len(records)):
            prev_t, _, prev_box = records[i - 1]
            curr_t, _, curr_box = records[i]

            if curr_t <= prev_t:
                errors.append(
                    f"[Temporal Error] Track '{track_id}': "
                    f"Non-increasing timestamps ({prev_t}ms to {curr_t}ms)."
                )
                continue

            dx = abs(curr_box[0] - prev_box[0])
            dy = abs(curr_box[1] - prev_box[1])

            if dx > 250 or dy > 250:
                errors.append(
                    f"[Temporal Drift] Track '{track_id}': "
                    f"Large spatial jump ({dx}px, {dy}px) "
                    f"between {prev_t}ms and {curr_t}ms."
                )

    # Generate QA report.
    print("\n=== VLA Dataset Quality Assurance Report ===")
    print(f"Frames Audited:      {len(frames)}")
    print(f"Annotations Audited: {len(annotation_ids)}")
    print(f"Object Tracks:       {len(track_history)}")
    print(f"QA Issues Found:     {len(errors)}")

    if errors:
        print("\nQA ISSUES:")
        for error in errors:
            print(f" - {error}")

        print("\nSTATUS: FAILED")
        return False

    print("\nSTATUS: PASSED")
    return True


if __name__ == "__main__":
    target = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "sample_vla_annotations.json"
    )

    sys.exit(0 if audit_vla_dataset(target) else 1)
