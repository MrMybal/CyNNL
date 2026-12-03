// Copyright (c) 2026 CyNNL Contributors
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "cynnl/core/types.hpp"

#include <string>
#include <type_traits>

using namespace cynnl;

TEST_CASE("Status / Result basics (DeviceError, vkResult, nodiscard Result)") {
    const Status ok = Status::success();
    CHECK(ok.ok());
    CHECK(ok.vkResult == 0);

    const Status err = Status::error(StatusCode::InvalidArgument, "bad");
    CHECK_FALSE(err.ok());
    CHECK(err.vkResult == 0);
    CHECK(err.message == "bad");

    const Status dev = Status::deviceError(-4, "vkQueueSubmit failed");
    CHECK_FALSE(dev.ok());
    CHECK(dev.code == StatusCode::DeviceError);
    CHECK(dev.vkResult == -4);
    CHECK(dev.message == "vkQueueSubmit failed");

    // Existing numeric values must not move (DeviceError is appended).
    CHECK(static_cast<uint32_t>(StatusCode::OutOfRange) == 6u);
    CHECK(static_cast<uint32_t>(StatusCode::DeviceError) == 7u);

    Result<int> r = 5;
    REQUIRE(r.ok());
    CHECK(r.value() == 5);

    Result<std::string> e = Status::error(StatusCode::IoError, "io");
    CHECK_FALSE(e.ok());
    CHECK(e.status().code == StatusCode::IoError);
}
