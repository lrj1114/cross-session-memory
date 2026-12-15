cmake_minimum_required(VERSION 3.22)
project(daaam_metadata_sync LANGUAGES CXX)

find_package(hydra CONFIG REQUIRED)
find_package(config_utilities CONFIG REQUIRED)
find_package(spark_dsg CONFIG REQUIRED)
find_package(glog CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)

add_library(daaam_metadata_sync SHARED file_metadata_sync.cpp)
target_compile_features(daaam_metadata_sync PRIVATE cxx_std_17)
target_link_libraries(daaam_metadata_sync PRIVATE
    hydra::hydra
    config_utilities::config_utilities
    spark_dsg::spark_dsg
    glog::glog
    nlohmann_json::nlohmann_json
)
