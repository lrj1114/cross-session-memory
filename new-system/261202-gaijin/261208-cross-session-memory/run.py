"""Single-visit baseline release, including source boxes and Chinese descriptions."""
import importlib.util
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile

from memory_inputs import HERE, path_ref
from reconcile_session import write_json
from memory_inputs import snapshot
import numpy as np


def main():
    module = importlib.util.spec_from_file_location("original_baseline_cli", HERE.parent / "run.py")
    legacy = importlib.util.module_from_spec(module)
    sys.path.append(str(HERE.parent))
    module.loader.exec_module(legacy)
    args = legacy.parser().parse_args()
    if args.command != "baseline":
        return legacy.main()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    for field in ("map_root", "dataset_root", "evidence_root"):
        value = getattr(args, field)
        if value is not None:
            setattr(args, field, value.resolve())
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".park-baseline-", dir=output.parent) as scratch:
        args.output = Path(scratch) / "release"
        legacy.make_baseline(args)
        config = {"session_id": args.recording_id, "seq_no": 1,
                  "dataset_path": str(Path(args.dataset_root or legacy.PHASE1_DATASET).resolve()),
                  "snapshot_db": str(args.output / "memory.sqlite3")}
        inputs = Path(scratch) / "inputs.json"
        write_json(inputs, {"sessions": [config]})
        quality_dir = Path(scratch) / "quality"
        quality_dir.mkdir()
        translation_cache = HERE / "snapshot-quality" / f"{args.recording_id}-translations.json"
        if translation_cache.is_file():
            shutil.copyfile(translation_cache, quality_dir / translation_cache.name)
        subprocess.run([sys.executable, "-B", str(HERE / "snapshot_quality.py"), args.recording_id,
                        "--inputs", str(inputs), "--out", str(quality_dir)], check=True)
        quality = quality_dir / f"{args.recording_id}.json"
        sidecar = args.output / "snapshot-quality.json"
        write_json(sidecar, json.loads(quality.read_text()))
        snapshot({**config, "snapshot_quality_path": str(sidecar), "require_grate_review": True}, np.eye(4))
        args.output.rename(output)
    print(f"Frozen snapshot quality: {path_ref(output / 'snapshot-quality.json')}")


if __name__ == "__main__":
    main()
