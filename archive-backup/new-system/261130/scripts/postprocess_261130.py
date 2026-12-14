"""Postprocess 261130 scene graph using DAAAM's online BOTH features (ViT-L-14 + Sentence-T5-XL)
plus native region clustering, hierarchy B0, retrieval index, and local Qwen3-4B region summaries.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from scipy.spatial import cKDTree
import spark_dsg as sdsg
import yaml

DAAAM_TOOLS = Path("/home/jialianzheng/park-memory/daaam-tools")
if str(DAAAM_TOOLS) not in sys.path:
    sys.path.insert(0, str(DAAAM_TOOLS))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map-dir", type=Path, required=True, help="Output map directory containing dsg.json")
    p.add_argument("--output-dir", type=Path, required=True, help="New semantics output directory")
    p.add_argument("--cluster-template", type=Path, required=True)
    p.add_argument("--llm", action="store_true", help="Use local Qwen3-4B for region summaries")
    args = p.parse_args()

    map_dir = args.map_dir.resolve()
    sem_dir = args.output_dir.resolve()
    sem_dir.mkdir(parents=True, exist_ok=False)
    t0 = time.monotonic()

    # 1. Inspect online features already saved in map/dsg.json and export retrieval index
    graph = sdsg.DynamicSceneGraph.load(str(map_dir / "dsg.json"))
    meta = dict(graph.metadata.get())
    features = meta.get("features", {})
    descriptions = {}
    for layer_name in ("OBJECTS", "BACKGROUND_OBJECTS"):
        if not graph.has_layer(layer_name):
            continue
        for n in graph.get_layer(layer_name).nodes:
            desc = str(n.attributes.metadata.get().get("description") or n.attributes.name or "")
            if desc.strip().lower() not in ("", "unknown") and not desc.startswith("label_"):
                descriptions[str(n.attributes.semantic_label)] = desc
    if (map_dir / "corrections.yaml").exists():
        corr_yaml = yaml.safe_load((map_dir / "corrections.yaml").read_text()) or {}
        for item in corr_yaml.get("label_names", []):
            desc = str(item.get("name", ""))
            if desc.strip().lower() not in ("", "unknown") and not desc.startswith("label_"):
                descriptions[str(item["label"])] = desc

    both_ids, clip_vecs, sent_vecs = [], [], []
    for sid, desc in descriptions.items():
        f = features.get(str(sid)) or features.get(int(sid) if str(sid).isdigit() else sid)
        if not f:
            continue
        cf = f.get("clip_feature")
        sf = f.get("sentence_embedding_feature")
        if cf and sf:
            both_ids.append(str(sid))
            clip_vecs.append(np.asarray(cf, dtype=np.float32))
            sent_vecs.append(np.asarray(sf, dtype=np.float32))

    # Normalize keys to string IDs in dsg_updated.json for C++ cluster_places
    norm_features = {}
    for k, v in features.items():
        norm_features[str(k)] = v
    meta["features"] = norm_features
    graph.metadata.set(meta)
    dsg_updated = sem_dir / "dsg_updated.json"
    graph.save(str(dsg_updated))
    (sem_dir / "descriptions.json").write_text(json.dumps(descriptions, ensure_ascii=False, indent=2) + "\n")
    if both_ids:
        np.savez(
            sem_dir / "retrieval-index.npz",
            semantic_ids=np.asarray(both_ids),
            clip_embeddings=np.stack(clip_vecs),
            sentence_embeddings=np.stack(sent_vecs),
        )

    # 2. Run native C++ cluster_places with feature_type: BOTH
    native_bin_dir = Path("/home/jialianzheng/park-memory/daaam-runtime/performance-completion-20261030/native-build")
    building_yaml = Path("/home/jialianzheng/park-memory/daaam-runtime/performance-completion-20261030/building-only.yaml")
    clustered_dsg = sem_dir / "clustered_dsg.json"
    hierarchical_dsg = sem_dir / "hierarchical_dsg.json"

    cfg = yaml.safe_load(args.cluster_template.read_text())
    cfg["src_path"] = str(dsg_updated)
    cfg["dst_path"] = str(clustered_dsg)
    cluster_cfg_path = sem_dir / "cluster-config.yaml"
    cluster_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    env = os.environ.copy()
    ws = Path.home() / "daaam-ws/install/lib"
    rt_lib = Path("/home/jialianzheng/park-memory/daaam-runtime/env/lib")
    env["LD_LIBRARY_PATH"] = f"{ws}:{rt_lib}:{env.get('LD_LIBRARY_PATH', '')}"

    cluster_proc = subprocess.run(
        [str(native_bin_dir / "cluster_places"), str(cluster_cfg_path)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    (sem_dir / "cluster_places.log").write_text(cluster_proc.stdout + "\n" + cluster_proc.stderr)

    # 3. Build B0 building container hierarchy
    hier_proc = subprocess.run(
        [str(native_bin_dir / "build_hierarchy"), str(clustered_dsg), str(hierarchical_dsg), str(building_yaml)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    (sem_dir / "build_hierarchy.log").write_text(hier_proc.stdout + "\n" + hier_proc.stderr)

    # 4. Region summaries using BOTH concatenated features for diversity + local Qwen3-4B
    h_graph = sdsg.DynamicSceneGraph.load(str(hierarchical_dsg))
    places = list(h_graph.get_layer("TRAVERSABILITY").nodes)
    place_to_region = {}
    if h_graph.has_layer("ROOMS"):
        for room in h_graph.get_layer("ROOMS").nodes:
            for child_id in room.children():
                place_to_region[int(child_id)] = room.id.value

    summaries = []
    unassigned = 0
    assigned_total = 0
    if places and h_graph.has_layer("ROOMS") and h_graph.get_layer("ROOMS").num_nodes() > 0:
        tree = cKDTree([np.asarray(n.attributes.position) for n in places])
        by_region = {r.id.value: [] for r in h_graph.get_layer("ROOMS").nodes}
        for layer_name in ("OBJECTS", "BACKGROUND_OBJECTS"):
            if not h_graph.has_layer(layer_name):
                continue
            for node in h_graph.get_layer(layer_name).nodes:
                sid = str(node.attributes.semantic_label)
                desc = descriptions.get(sid) or str(node.attributes.metadata.get().get("description") or "")
                f = norm_features.get(sid, {})
                cf = f.get("clip_feature")
                sf = f.get("sentence_embedding_feature")
                if not cf or not sf or desc.strip().lower() in ("", "unknown"):
                    continue
                c_vec = np.asarray(cf, dtype=np.float32)
                s_vec = np.asarray(sf, dtype=np.float32)
                c_vec /= max(float(np.linalg.norm(c_vec)), 1e-10)
                s_vec /= max(float(np.linalg.norm(s_vec)), 1e-10)
                combined = np.concatenate([c_vec, s_vec])
                combined /= max(float(np.linalg.norm(combined)), 1e-10)

                dists, idxs = tree.query(np.asarray(node.attributes.position), k=min(5, len(places)))
                assignment = None
                for d, idx_p in zip(np.atleast_1d(dists), np.atleast_1d(idxs)):
                    rid = place_to_region.get(places[int(idx_p)].id.value)
                    if rid is not None and d <= 5.0:
                        assignment = (rid, float(d))
                        break
                if assignment is None:
                    unassigned += 1
                    continue
                rid, d = assignment
                assigned_total += 1
                by_region[rid].append(
                    dict(
                        id=str(node.id),
                        node_id=node.id.value,
                        description=desc,
                        position_m=np.asarray(node.attributes.position).tolist(),
                        distance_to_place_m=d,
                        feature=combined,
                        layer=layer_name,
                    )
                )

        reasoner = None
        if args.llm:
            from local_scene_reasoner import LocalSceneReasoner

            reasoner = LocalSceneReasoner()

        for room in h_graph.get_layer("ROOMS").nodes:
            pool = by_region[room.id.value]
            selected = []
            if pool:
                v = np.stack([o["feature"] for o in pool])
                selected = [int(np.argmin(v @ v.mean(axis=0)))]
                while len(selected) < min(8, len(pool)):
                    score = (v @ v[selected].T).max(axis=1)
                    score[selected] = np.inf
                    selected.append(int(np.argmin(score)))
            evidence = [{k: val for k, val in pool[i].items() if k != "feature"} for i in selected]
            text = (
                "观测描述摘录：" + "；".join(o["description"] for o in evidence[:5])
                if evidence
                else "该区域暂无可关联的有效对象描述。"
            )
            overview = None
            if reasoner and evidence:
                ids, _ = reasoner.select_evidence(
                    "Select diverse observations that characterize this semantic region.", evidence, 5
                )
                chosen = [o for o in evidence if o["id"] in ids] or evidence[:5]
                text = "根据区域内候选描述，代表性观测包括：" + "；".join(o["description"] for o in chosen)
                overview = reasoner.explain_evidence(
                    "为这个自动聚类区域概括观测外观；不推断真实房间名称、建筑名称或用途。", chosen
                )
            rmeta = dict(room.attributes.metadata.get())
            rmeta.update(
                region_label=f"自动聚类区域 {room.id.category_id}",
                region_description=text,
                description=text,
                summary_method=(
                    "local Qwen3-4B selects evidence IDs from BOTH (ViT-L-14 + Sentence-T5-XL) diversity pool"
                    if reasoner
                    else "extractive"
                ),
                summary_evidence_ids=[o["id"] for o in evidence],
            )
            if overview:
                rmeta["llm_overview_zh"] = overview
            room.attributes.metadata.set(rmeta)
            summaries.append(
                dict(
                    region_id=str(room.id),
                    node_id=room.id.value,
                    num_places=len(room.children()),
                    num_associated_fragments=len(pool),
                    **rmeta,
                    evidence=evidence,
                )
            )

    h_graph.save(str(sem_dir / "clustered_dsg_with_summaries.json"))
    (sem_dir / "region_summaries.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n")
    report = dict(
        described_ids=len(descriptions),
        both_feature_ids=len(both_ids),
        clip_dim=int(clip_vecs[0].shape[0]) if clip_vecs else 0,
        sentence_dim=int(sent_vecs[0].shape[0]) if sent_vecs else 0,
        places=len(places),
        clustered_places=len(place_to_region),
        regions=len(summaries),
        buildings=h_graph.get_layer("BUILDINGS").num_nodes() if h_graph.has_layer("BUILDINGS") else 0,
        assigned_fragments=assigned_total,
        unassigned_described_fragments=unassigned,
        objects_after_cluster_merge=(
            h_graph.get_layer("OBJECTS").num_nodes() if h_graph.has_layer("OBJECTS") else 0
        ),
        clustering_features="BOTH: online OpenCLIP ViT-L-14 (768D) + online Sentence-T5-XL (768D)",
        summary_model="local Qwen3-4B (GGUF via loopback llama-server)" if args.llm else "extractive",
        elapsed_s=round(time.monotonic() - t0, 2),
    )
    (sem_dir / "hierarchy-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
