// Invoke Hydra's own room/building update functors on an existing graph.
#include <config_utilities/parsing/yaml.h>
#include <hydra/backend/dsg_updater.h>
#include <spark_dsg/dynamic_scene_graph.h>
#include <glog/logging.h>
#include <iostream>
int main(int argc, char** argv) {
  if (argc != 4) { std::cerr << "build_hierarchy INPUT OUTPUT CONFIG\n"; return 2; }
  google::InitGoogleLogging(argv[0]);
  FLAGS_logtostderr = 1;
  auto graph = spark_dsg::DynamicSceneGraph::load(argv[1]);
  auto shared = std::make_shared<hydra::SharedDsgInfo>(hydra::SharedDsgInfo::Config{});
  shared->graph = graph->clone();
  auto cfg = config::fromYaml<hydra::DsgUpdater::Config>(YAML::LoadFile(argv[3]));
  hydra::DsgUpdater updater(cfg, graph, shared);
  hydra::UpdateInfo::ConstPtr info(new hydra::UpdateInfo{0,nullptr,nullptr,true});
  updater.callUpdateFunctions(0,info);
  for (const auto& [name, _] : shared->graph->layer_names()) {
    std::cout << name << ": " << shared->graph->getLayer(name).numNodes() << "\n";
  }
  shared->graph->save(argv[2]);
  return 0;
}
