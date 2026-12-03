set(CYNNL_SLANG_WARNINGS_AS_ERRORS ${CYNNL_WARNINGS_AS_ERRORS})

set(_vk_test_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/generated_spv")
file(MAKE_DIRECTORY "${_vk_test_gen_dir}")

set(_vk_test_public_deps
    "${PROJECT_SOURCE_DIR}/shaders/public/cynnl.slang"
    "${PROJECT_SOURCE_DIR}/shaders/public/cynnl_common.slang"
    "${PROJECT_SOURCE_DIR}/shaders/public/cynnl_encodings.slang"
    "${PROJECT_SOURCE_DIR}/shaders/public/cynnl_mlp_inline.slang"
)

cynnl_add_slang_shader(
    NAME client_inline_test
    SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/client_inline_test.slang"
    ENTRY mainClientInline
    STAGE compute
    PROFILE spirv_1_6
    OUTPUT_DIR "${_vk_test_gen_dir}"
    DEPENDS ${_vk_test_public_deps}
)

add_executable(cynnl-tests-vulkan
    main.cpp
    vk_test_harness.cpp
    test_parity_encodings.cpp
    test_parity_mlp_backends.cpp
    test_parity_training.cpp
    test_parity_coop.cpp
    test_v02_fused_inline.cpp
    test_v03_contract.cpp
    test_v03_submit.cpp
    "${_vk_test_gen_dir}/client_inline_test_spv.hpp"
)

target_include_directories(cynnl-tests-vulkan
    PRIVATE
        "${_vk_test_gen_dir}"
)

target_link_libraries(cynnl-tests-vulkan
    PRIVATE
        cynnl::vk
        cynnl::vk_headless
        doctest::doctest
)

cynnl_configure_target(cynnl-tests-vulkan)
add_test(NAME cynnl-tests-vulkan COMMAND cynnl-tests-vulkan)
