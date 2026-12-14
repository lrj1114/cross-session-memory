# Native semantic scene tools

`cluster_places.cpp` adapts the upstream DAAAM/Hydra ROS example:
https://github.com/MIT-SPARK/Hydra-ROS/blob/project/daaam/hydra_ros/app/cluster_places.cpp
Original Git blob: 837ce4bc (full original retained in performance-completion-20261030/official-cluster-places.cpp).
It retains upstream semantic clustering, replaces ROS parameters/UI with a YAML argument, and runs once. Retain upstream source headers and licenses. `build_hierarchy.cpp` invokes Hydra's upstream DsgUpdater building functor; the building represents a scene container, not building recognition.

Build against this workspace's Hydra install:

    cmake -S daaam-tools/native_scene_tools -B daaam-runtime/performance-completion-20261030/native-build -DCMAKE_PREFIX_PATH=/home/jialianzheng/daaam-ws/install
    cmake --build daaam-runtime/performance-completion-20261030/native-build -j 8

Use `source daaam-runtime/activate.sh` before running. Configs and run outputs are in `daaam-runtime/performance-completion-20261030/`. Current features are CLIP embeddings of predicted descriptions, not the paper's combined image CLIP and sentence-T5 features. Five clusters have not been validated as five real rooms.
