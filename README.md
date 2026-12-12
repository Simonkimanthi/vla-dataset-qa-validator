
# VLA Dataset Quality Assurance (QA) Validator

A lightweight Python tool for validating Vision-Language-Action (VLA) and computer vision annotation datasets before model training.

## Features

### 1. Schema Integrity
- Checks annotation-to-frame references.
- Detects missing and duplicate frame IDs.
- Detects missing and duplicate annotation IDs.
- Validates required fields and data types.

### 2. Action Vocabulary Validation
- Ensures action labels belong to the approved project vocabulary.
- Identifies annotations containing unsupported action labels.

### 3. Bounding Box Validation
- Checks bounding box structure.
- Detects non-numeric and non-positive dimensions.
- Identifies coordinates outside frame boundaries.

### 4. Temporal Tracking Consistency
- Organizes annotations by object track.
- Checks timestamp ordering.
- Detects unusually large bounding-box movements between consecutive observations.

## Requirements

- Python 3.8 or newer.
- No external Python dependencies.

## Repository Structure

```text
vla-dataset-qa-validator/
├── validate_vla_dataset.py
├── sample_vla_annotations.json
└── README.md
```

## Usage

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/vla-dataset-qa-validator.git
```

Navigate into the project:

```bash
cd vla-dataset-qa-validator
```

Run the validator:

```bash
python validate_vla_dataset.py sample_vla_annotations.json
```

You can also validate another dataset:

```bash
python validate_vla_dataset.py path/to/your_dataset.json
```

## Expected Output

```text
=== VLA Dataset Quality Assurance Report ===
Frames Audited:      3
Annotations Audited: 3
Object Tracks:       1
QA Issues Found:     0

STATUS: PASSED
```

## Exit Codes

| Code | Meaning |
|---|---|
| 0 | Dataset passed validation |
| 1 | Validation failed or input could not be processed |

## Limitations

- The temporal drift threshold is a fixed 250-pixel displacement.
- Temporal validation uses bounding-box top-left coordinates.
- The tool does not inspect actual video frames.
- Passing validation does not guarantee annotation correctness.

## License

MIT License
