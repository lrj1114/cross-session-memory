"""Generate 32,767-label pseudo-semantic CSV & YAML files for full-resolution 1280x720 DAAAM."""
from pathlib import Path
import yaml


def main():
    num_labels = 32767  # Fits signed int16, uint16, int32, uint32; >2.6x full-res 9,940-frame track count
    out_dir = Path(__file__).resolve().parents[1] / "config"
    csv_path = out_dir / f"labels-{num_labels}.csv"
    yaml_path = out_dir / f"labels-{num_labels}.yaml"

    # Deterministic 24-bit bijective stride modulo 2^24 - 1 (coprime to 16,777,215) so all RGBs are unique
    colors = [(0, 0, 0)]
    seen = {(0, 0, 0)}
    stride = 1046527  # prime, coprime to 2^24
    val = 0
    for _ in range(1, num_labels):
        while True:
            val = (val + stride) & 0xFFFFFF
            rgb = ((val >> 16) & 0xFF, (val >> 8) & 0xFF, val & 0xFF)
            if rgb not in seen:
                seen.add(rgb)
                colors.append(rgb)
                break

    assert len(colors) == num_labels and len(seen) == num_labels

    with csv_path.open("w") as f:
        f.write("name,red,green,blue,alpha,id\n")
        for i, (r, g, b) in enumerate(colors):
            f.write(f"label_{i},{r},{g},{b},255,{i}\n")

    yaml_content = {
        "dynamic_labels": [],
        "invalid_labels": [],
        "label_names": [{"label": i, "name": f"label_{i}"} for i in range(num_labels)],
        "object_labels": list(range(1, num_labels)),
        "surface_places_labels": [],
        "total_semantic_labels": num_labels,
    }
    with yaml_path.open("w") as f:
        yaml.safe_dump(yaml_content, f, sort_keys=False)

    print(f"Generated {csv_path} and {yaml_path} with {num_labels} unique labels.")


if __name__ == "__main__":
    main()
