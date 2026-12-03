add_executable(cynnl-bench
    main.cpp
    "${PROJECT_SOURCE_DIR}/tests/vulkan/vk_test_harness.cpp"
)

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
