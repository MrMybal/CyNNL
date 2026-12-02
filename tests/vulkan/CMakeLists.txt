add_executable(cynnl-tests-vulkan
    main.cpp
    vk_test_harness.cpp
    test_parity_encodings.cpp
    test_parity_mlp_backends.cpp
    test_parity_training.cpp
    test_parity_coop.cpp
)

target_link_libraries(cynnl-tests-vulkan
    PRIVATE
        cynnl::vk
        doctest::doctest
)

cynnl_configure_target(cynnl-tests-vulkan)
add_test(NAME cynnl-tests-vulkan COMMAND cynnl-tests-vulkan)
