#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include <config_utilities/config.h>
#include <config_utilities/factory.h>
#include <config_utilities/printing.h>
#include <config_utilities/validation.h>
#include <glog/logging.h>
#include <nlohmann/json.hpp>

#include <hydra/backend/association_strategies.h>
#include <hydra/backend/update_functions.h>
#include <hydra/utils/daaam_labels.h>
#include <spark_dsg/node_attributes.h>
#include <spark_dsg/node_symbol.h>

namespace hydra {

struct KhronosNearestNode : public AssociationStrategy {
  struct Config {
    size_t num_merges_to_consider = 12;
  } const config;

  KhronosNearestNode(const Config& cfg, const SceneGraphLayer& layer)
      : config(cfg) {
    node_finder = NearestNodeFinder::fromLayer(
        layer, [](const SceneGraphNode&) { return true; });
  }

  ~KhronosNearestNode() override = default;

  spark_dsg::LayerView candidates(const SceneGraphLayer& layer,
                                  const SceneGraphNode& node) const override {
    if (!node_finder) {
      return {};
    }
    const auto& from_attrs = node.attributes();
    std::set<NodeId> cand_ids;
    node_finder->find(
        from_attrs.position,
        config.num_merges_to_consider,
        true,
        [&cand_ids, &node](NodeId cand_id, size_t, double) {
          // Merge newer duplicate object node (larger ID) into earlier canonical node (smaller ID)
          if (cand_id < node.id) {
            cand_ids.insert(cand_id);
          }
        });
    return spark_dsg::LayerView(
        layer, [cand_ids](const auto& other) { return cand_ids.count(other.id) > 0; });
  }

  NearestNodeFinder::Ptr node_finder;
};

void declare_config(KhronosNearestNode::Config& config) {
  using namespace config;
  name("KhronosNearestNode::Config");
  field(config.num_merges_to_consider, "num_merges_to_consider");
}

namespace {

struct SharedSyncState {
  std::mutex mutex;
  std::filesystem::file_time_type last_mtime{};
  bool has_last_mtime = false;
  std::set<std::string> synced_ids;
  std::set<spark_dsg::SemanticLabel> newly_synced_labels;
  std::set<NodeId> pending_eval_nodes;
  std::vector<NodeId> pulsed_nodes;
  size_t sync_batches = 0;
  size_t backend_spins = 0;
  size_t last_logged_merges = 99999999;
  size_t last_logged_batches = 99999999;
  uint64_t last_timestamp_ns = 0;
  double merge_threshold = 0.5;
};

SharedSyncState& sharedState() {
  static SharedSyncState state;
  return state;
}

}  // namespace

struct FileMetaDataSyncFunctor : public UpdateFunctor {
  struct Config {
    std::string features_json_path = "";
    std::string audit_json_path = "";
    double merge_threshold = 0.5;
    DaaamLabels::Config daaam_labels;
  } const config;

  explicit FileMetaDataSyncFunctor(const Config& cfg)
      : config(config::checkValid(cfg)) {
    DaaamLabels::setup(config.daaam_labels);
    {
      std::lock_guard<std::mutex> lock(sharedState().mutex);
      sharedState().merge_threshold = config.merge_threshold;
    }
    LOG(INFO) << "[FileMetaDataSyncFunctor] Initialized with features_json_path="
              << config.features_json_path
              << ", feature_type=" << static_cast<int>(config.daaam_labels.feature_type);
  }

  void call(const DynamicSceneGraph& unmerged_const,
            SharedDsgInfo& dsg,
            const UpdateInfo::ConstPtr& info) const override {
    auto& st = sharedState();
    std::lock_guard<std::mutex> lock(st.mutex);
    auto& unmerged = const_cast<DynamicSceneGraph&>(unmerged_const);

    // Defensive cleanup in case previous spin exited before zz_metadata_audit
    for (const auto node_id : st.pulsed_nodes) {
      if (auto node = unmerged.findNode(node_id)) {
        node->attributes().is_active = false;
      }
      if (dsg.graph) {
        if (auto tnode = dsg.graph->findNode(node_id)) {
          tnode->attributes().is_active = false;
        }
      }
    }
    st.pulsed_nodes.clear();

    if (!config.features_json_path.empty() &&
        std::filesystem::exists(config.features_json_path)) {
      std::error_code ec;
      const auto mtime = std::filesystem::last_write_time(config.features_json_path, ec);
      if (!ec && (!st.has_last_mtime || mtime != st.last_mtime)) {
        try {
          std::ifstream ifs(config.features_json_path);
          if (ifs.is_open()) {
            nlohmann::json j;
            ifs >> j;
            if (j.contains("features") && j["features"].is_object()) {
              nlohmann::json new_entries = nlohmann::json::object();
              for (auto it = j["features"].begin(); it != j["features"].end(); ++it) {
                if (st.synced_ids.insert(it.key()).second) {
                  new_entries[it.key()] = it.value();
                  try {
                    st.newly_synced_labels.insert(
                        static_cast<spark_dsg::SemanticLabel>(std::stoul(it.key())));
                  } catch (...) {
                  }
                }
              }
              if (!new_entries.empty()) {
                nlohmann::json patch;
                patch["features"] = new_entries;
                unmerged.metadata.add(patch);
                if (dsg.graph) {
                  dsg.graph->metadata.add(patch);
                }
                ++st.sync_batches;
              }
              st.last_mtime = mtime;
              st.has_last_mtime = true;
            }
          }
        } catch (const std::exception& e) {
          LOG(WARNING) << "[FileMetaDataSyncFunctor] JSON read skipped: " << e.what();
        }
      }
    }

    if (unmerged.hasLayer(DsgLayers::OBJECTS)) {
      auto& objects = unmerged.getLayer(DsgLayers::OBJECTS);

      // Map newly synced semantic labels to existing object nodes
      if (!st.newly_synced_labels.empty()) {
        std::set<spark_dsg::SemanticLabel> matched_labels;
        for (auto& [node_id, node] : objects.nodes()) {
          auto attrs = node->tryAttributes<ObjectNodeAttributes>();
          if (!attrs) continue;
          if (st.newly_synced_labels.count(attrs->semantic_label)) {
            matched_labels.insert(attrs->semantic_label);
            if (!attrs->is_active) {
              st.pending_eval_nodes.insert(node_id);
            }
          }
        }
        for (const auto lbl : matched_labels) {
          st.newly_synced_labels.erase(lbl);
        }
      }

      // Pulse inactive newly-described nodes active for UpdateObjectsFunctor,
      // ensuring two intersecting inactive nodes are not both pulsed simultaneously
      // (NearestNode pairs active query nodes against inactive candidate nodes).
      for (auto it = st.pending_eval_nodes.begin(); it != st.pending_eval_nodes.end();) {
        const NodeId nid = *it;
        if (dsg.merges.count(nid)) {
          it = st.pending_eval_nodes.erase(it);
          continue;
        }
        auto node = unmerged.findNode(nid);
        if (!node) {
          it = st.pending_eval_nodes.erase(it);
          continue;
        }
        auto attrs = node->tryAttributes<ObjectNodeAttributes>();
        if (!attrs) {
          it = st.pending_eval_nodes.erase(it);
          continue;
        }
        if (attrs->is_active) {
          it = st.pending_eval_nodes.erase(it);
          continue;
        }

        bool intersects_active = false;
        for (const auto& [other_id, other_ptr] : objects.nodes()) {
          if (other_id == nid) continue;
          const auto oattrs = other_ptr->tryAttributes<ObjectNodeAttributes>();
          if (!oattrs || !oattrs->is_active) continue;
          if (attrs->bounding_box.intersects(oattrs->bounding_box)) {
            intersects_active = true;
            break;
          }
        }

        if (!intersects_active) {
          attrs->is_active = true;
          if (dsg.graph) {
            if (auto tnode = dsg.graph->findNode(nid)) {
              tnode->attributes().is_active = true;
            }
          }
          st.pulsed_nodes.push_back(nid);
          it = st.pending_eval_nodes.erase(it);
        } else {
          // Leave inactive on this spin so the intersecting active node can match it;
          // keep in pending_eval_nodes for a follow-up spin if still unmerged.
          ++it;
        }
      }
    }

    st.last_timestamp_ns = info ? info->timestamp_ns : 0;
  }
};

struct FileMetaDataAuditFunctor : public UpdateFunctor {
  struct Config {
    std::string audit_json_path = "";
  } const config;

  explicit FileMetaDataAuditFunctor(const Config& cfg)
      : config(config::checkValid(cfg)) {}

  void call(const DynamicSceneGraph& unmerged_const,
            SharedDsgInfo& dsg,
            const UpdateInfo::ConstPtr& info) const override {
    auto& st = sharedState();
    std::lock_guard<std::mutex> lock(st.mutex);
    auto& unmerged = const_cast<DynamicSceneGraph&>(unmerged_const);

    for (const auto node_id : st.pulsed_nodes) {
      if (auto node = unmerged.findNode(node_id)) {
        node->attributes().is_active = false;
      }
      if (dsg.graph) {
        if (auto tnode = dsg.graph->findNode(node_id)) {
          tnode->attributes().is_active = false;
        }
      }
    }
    st.pulsed_nodes.clear();
    ++st.backend_spins;
    if (info && info->timestamp_ns > 0) {
      st.last_timestamp_ns = info->timestamp_ns;
    }

    if (config.audit_json_path.empty()) {
      return;
    }

    size_t object_merges = 0;
    nlohmann::json merge_pairs = nlohmann::json::array();
    for (const auto& [from_id, to_id] : dsg.merges) {
      if (NodeSymbol(from_id).category() == 'O') {
        ++object_merges;
        if (merge_pairs.size() < 250) {
          int from_sem = -1, to_sem = -1;
          float score = -1.0f;
          if (const auto fn = unmerged.findNode(from_id)) {
            if (const auto fa = fn->tryAttributes<ObjectNodeAttributes>()) {
              from_sem = static_cast<int>(fa->semantic_label);
            }
          }
          if (const auto tn = unmerged.findNode(to_id)) {
            if (const auto ta = tn->tryAttributes<ObjectNodeAttributes>()) {
              to_sem = static_cast<int>(ta->semantic_label);
            }
          }
          if (from_sem >= 0 && to_sem >= 0) {
            score = DaaamLabels::getScore(unmerged, from_sem, to_sem);
          }
          merge_pairs.push_back({
              {"from_node", NodeSymbol(from_id).str()},
              {"to_node", NodeSymbol(to_id).str()},
              {"from_semantic_id", from_sem},
              {"to_semantic_id", to_sem},
              {"similarity_score", score},
          });
        }
      }
    }

    if (object_merges != st.last_logged_merges ||
        st.sync_batches != st.last_logged_batches || st.backend_spins % 5 == 0) {
      st.last_logged_merges = object_merges;
      st.last_logged_batches = st.sync_batches;

      size_t intersecting_pairs = 0;
      size_t intersecting_with_both_features = 0;
      size_t intersecting_above_threshold = 0;
      nlohmann::json top_candidates = nlohmann::json::array();
      if (unmerged.hasLayer(DsgLayers::OBJECTS)) {
        const auto& objects = unmerged.getLayer(DsgLayers::OBJECTS);
        std::vector<const SceneGraphNode*> vec;
        vec.reserve(objects.numNodes());
        for (const auto& [nid, nptr] : objects.nodes()) {
          vec.push_back(nptr.get());
        }
        for (size_t i = 0; i < vec.size(); ++i) {
          const auto a = vec[i]->tryAttributes<ObjectNodeAttributes>();
          if (!a) continue;
          for (size_t j = i + 1; j < vec.size(); ++j) {
            const auto b = vec[j]->tryAttributes<ObjectNodeAttributes>();
            if (!b) continue;
            if (!a->bounding_box.intersects(b->bounding_box)) continue;
            ++intersecting_pairs;
            const auto fa = DaaamLabels::getFeature(unmerged, a->semantic_label);
            const auto fb = DaaamLabels::getFeature(unmerged, b->semantic_label);
            if (fa.size() > 0 && fb.size() > 0) {
              ++intersecting_with_both_features;
              const float s = DaaamLabels::getScore(fa, fb);
              if (s >= st.merge_threshold) {
                ++intersecting_above_threshold;
              }
              if (top_candidates.size() < 50) {
                top_candidates.push_back({
                    {"node_a", NodeSymbol(vec[i]->id).str()},
                    {"node_b", NodeSymbol(vec[j]->id).str()},
                    {"sem_a", a->semantic_label},
                    {"sem_b", b->semantic_label},
                    {"score", s},
                });
              }
            }
          }
        }
      }

      nlohmann::json report = {
          {"backend_spins", st.backend_spins},
          {"last_timestamp_ns", st.last_timestamp_ns},
          {"sync_batches", st.sync_batches},
          {"synced_feature_ids", st.synced_ids.size()},
          {"pending_unmatched_feature_labels", st.newly_synced_labels.size()},
          {"pending_eval_object_nodes", st.pending_eval_nodes.size()},
          {"unmerged_object_nodes",
           unmerged.hasLayer(DsgLayers::OBJECTS)
               ? unmerged.getLayer(DsgLayers::OBJECTS).numNodes()
               : 0},
          {"merged_object_nodes",
           (dsg.graph && dsg.graph->hasLayer(DsgLayers::OBJECTS))
               ? dsg.graph->getLayer(DsgLayers::OBJECTS).numNodes()
               : 0},
          {"online_object_merges_applied", object_merges},
          {"intersecting_bbox_pairs_in_unmerged", intersecting_pairs},
          {"intersecting_pairs_with_both_features", intersecting_with_both_features},
          {"intersecting_pairs_above_threshold", intersecting_above_threshold},
          {"applied_merge_pairs", merge_pairs},
          {"sample_intersecting_scored_pairs", top_candidates},
      };
      const auto tmp = config.audit_json_path + ".tmp";
      std::ofstream ofs(tmp);
      if (ofs.is_open()) {
        ofs << report.dump(2) << "\n";
        ofs.close();
        std::error_code ec;
        std::filesystem::rename(tmp, config.audit_json_path, ec);
      }
    }
  }
};

void declare_config(FileMetaDataSyncFunctor::Config& config) {
  using namespace config;
  name("FileMetaDataSyncFunctor::Config");
  field(config.features_json_path, "features_json_path");
  field(config.audit_json_path, "audit_json_path");
  field(config.merge_threshold, "merge_threshold");
  field(config.daaam_labels, "daaam_labels");
}

void declare_config(FileMetaDataAuditFunctor::Config& config) {
  using namespace config;
  name("FileMetaDataAuditFunctor::Config");
  field(config.audit_json_path, "audit_json_path");
}

namespace {
static const auto khronos_nn_reg =
    config::RegistrationWithConfig<AssociationStrategy,
                                   KhronosNearestNode,
                                   KhronosNearestNode::Config,
                                   const SceneGraphLayer&>(
        "KhronosNearestNode");

static const auto sync_reg =
    config::RegistrationWithConfig<UpdateFunctor,
                                   FileMetaDataSyncFunctor,
                                   FileMetaDataSyncFunctor::Config>(
        "FileMetaDataSyncFunctor");

static const auto audit_reg =
    config::RegistrationWithConfig<UpdateFunctor,
                                   FileMetaDataAuditFunctor,
                                   FileMetaDataAuditFunctor::Config>(
        "FileMetaDataAuditFunctor");
}  // namespace

}  // namespace hydra
