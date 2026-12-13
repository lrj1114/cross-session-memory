"""Inspect a complete recording without changing files or loading models.

Example:
    python3 new-system/preprocessing/run.py inspect data/original-recordings/20260813_152548
"""
import argparse
import json
from pathlib import Path


def file_summary(path):
    """Return the logical file size and file count of one entry."""
    if path.is_file():
        return {"bytes": path.stat().st_size, "files": 1}
    files = [entry for entry in path.rglob('*') if entry.is_file()]
    return {"bytes": sum(entry.stat().st_size for entry in files), "files": len(files)}


def inspect_recording(recording):
    """Read recording metadata and report which source files are available."""
    required = ['realsense.bag', 'realsense.metadata.json',
                'realsense.timestamps.csv', 'session_config.json']
    missing = [name for name in required if not (recording/name).is_file()]
    metadata_path = recording/'realsense.metadata.json'
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    entries = {path.name: file_summary(path) for path in sorted(recording.iterdir())}
    return {
        'recording': recording.name,
        'actual_directory': str(recording.resolve()),
        'enabled_camera_streams': metadata.get('streams'),
        'recorded_profiles': metadata.get('profiles', {}),
        'recording_duration_seconds': metadata.get('duration_s'),
        'missing_required_source_files': missing,
        'entries': entries,
        'total_bytes': sum(entry['bytes'] for entry in entries.values()),
        'total_files': sum(entry['files'] for entry in entries.values()),
        'check_scope': 'File presence, sizes and metadata only; no content checksum, '
                       'frame decoding, pose estimation or DAAAM processing performed.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path, help='One complete source recording directory')
    args = parser.parse_args()
    if not args.recording.is_dir():
        parser.error('Recording directory does not exist: '+str(args.recording))
    report = inspect_recording(args.recording)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report['missing_required_source_files'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
