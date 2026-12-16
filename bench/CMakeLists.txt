add_executable(cynnl-bench
    main.cpp
    "${PROJECT_SOURCE_DIR}/tests/vulkan/vk_test_harness.cpp"
    "${PROJECT_SOURCE_DIR}/tests/vulkan/test_programs.cpp"
)

# v0.4.1: the harness keeps its pipelines between runs and reads CyNNL's programs from the build
# when cynnl_vk embeds none (tests/vulkan/test_programs.cpp)
target_compile_definitions(cynnl-bench PRIVATE CYNNL_TEST_SPIRV_DIR="${CYNNL_SPIRV_OUTPUT_DIR}")

target_include_directories(cynnl-bench
    PRIVATE
        "${PROJECT_SOURCE_DIR}/tests/vulkan"
)

target_link_libraries(cynnl-bench
    PRIVATE
        cynnl::vk
        cynnl::vk_headless
)

cynnl_configure_target(cynnl-bench)
