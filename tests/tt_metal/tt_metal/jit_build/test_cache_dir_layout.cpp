// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// With TT_METAL_CACHE=<root>, every file of the kernel cache lands under <root>/tt-metal-cache/,
// as it does under the default root (~/.cache/tt-metal-cache/). The cache dir is a directory path
// that callers extend by string concatenation (<cache dir><build key>/kernels/...), so it must end
// in a separator; without one a build key's files go to a sibling <root>/tt-metal-cache<key>/.
//
// CompiledProgramStaysUnderCacheDir compiles one program in a fresh process of this binary (only
// CacheDirLayoutChild.* selected), on a mock Blackhole (host-only JIT, no silicon), with
// TT_METAL_CACHE set in that process only.

#include <gtest/gtest.h>

#include <sys/wait.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/kernel_types.hpp>
#include <tt-metalium/mesh_device.hpp>

#include "impl/program/program_impl.hpp"
#include "jit_build/build.hpp"
#include "jit_build/jit_device_config.hpp"
#include "llrt/hal.hpp"
#include "llrt/rtoptions.hpp"

namespace tt::tt_metal {
namespace cache_dir_layout_test {

namespace fs = std::filesystem;

constexpr const char* kChildEnv = "TT_METAL_CACHE_LAYOUT_CHILD";

// Sets (or, with nullopt, unsets) TT_METAL_CACHE for this object's lifetime, then restores it.
class ScopedCacheEnv {
public:
    explicit ScopedCacheEnv(const std::optional<std::string>& value) {
        if (const char* old = std::getenv("TT_METAL_CACHE")) {
            saved_ = old;
        }
        if (value) {
            ::setenv("TT_METAL_CACHE", value->c_str(), 1);
        } else {
            ::unsetenv("TT_METAL_CACHE");
        }
    }
    ~ScopedCacheEnv() {
        if (saved_) {
            ::setenv("TT_METAL_CACHE", saved_->c_str(), 1);
        } else {
            ::unsetenv("TT_METAL_CACHE");
        }
    }
    ScopedCacheEnv(const ScopedCacheEnv&) = delete;
    ScopedCacheEnv& operator=(const ScopedCacheEnv&) = delete;

private:
    std::optional<std::string> saved_;
};

// A fresh directory under the test temp dir, removed on success.
class CacheDirLayout : public ::testing::Test {
protected:
    void SetUp() override {
        auto pattern = (fs::temp_directory_path() / "cache_dir_layout_XXXXXX").string();
        const char* dir = ::mkdtemp(pattern.data());
        ASSERT_NE(dir, nullptr);
        root_ = dir;
    }
    void TearDown() override {
        if (!HasFailure() && !root_.empty()) {
            std::error_code ec;
            fs::remove_all(root_, ec);
        }
    }

    std::string expected_cache_dir() const { return (root_ / "tt-metal-cache").string() + "/"; }

    fs::path root_;
};

// Runs CacheDirLayoutChild.CompileBlankProgram in a fresh process of this binary, with ROOT as its
// TT_METAL_CACHE. Returns the child's exit status (0 on success).
int run_child(const fs::path& root) {
    const pid_t pid = ::fork();
    if (pid < 0) {
        return -1;
    }
    if (pid == 0) {
        ::setenv(kChildEnv, "1", 1);
        ::setenv("TT_METAL_CACHE", root.c_str(), 1);
        char exe[] = "/proc/self/exe";
        char filter[] = "--gtest_filter=CacheDirLayoutChild.*";
        char* argv[] = {exe, filter, nullptr};
        ::execv(exe, argv);
        ::_exit(127);
    }
    int status = 0;
    if (::waitpid(pid, &status, 0) != pid) {
        return -1;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

// The process CompiledProgramStaysUnderCacheDir runs: generate, build and load one program with two
// blank data-movement kernels and a blank compute kernel on a mock Blackhole.
TEST(CacheDirLayoutChild, CompileBlankProgram) {
    const char* child = std::getenv(kChildEnv);
    if (child == nullptr || std::string(child) != "1") {
        GTEST_SKIP() << "only run by CacheDirLayout.CompiledProgramStaysUnderCacheDir, in a child process";
    }
    experimental::configure_mock_mode(tt::ARCH::BLACKHOLE, 1);
    {
        auto mesh = distributed::MeshDevice::create_unit_mesh(0);
        Program program = CreateProgram();
        const CoreCoord core{0, 0};
        CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
            core,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
        CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
            core,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
        CreateKernel(program, "tests/tt_metal/tt_metal/test_kernels/compute/blank.cpp", core, ComputeConfig{});
        program.impl().compile(mesh.get());
        mesh->close();
    }
    experimental::disable_mock_mode();
}

TEST_F(CacheDirLayout, CacheDirIsADirectoryPath) {
    for (const std::string& value : {root_.string(), root_.string() + "/"}) {
        const ScopedCacheEnv env(value);
        const llrt::RunTimeOptions options;
        ASSERT_TRUE(options.is_cache_dir_specified()) << "TT_METAL_CACHE=" << value;
        EXPECT_EQ(options.get_cache_dir(), expected_cache_dir()) << "TT_METAL_CACHE=" << value;
        EXPECT_EQ(get_cache_root(options), expected_cache_dir()) << "TT_METAL_CACHE=" << value;
    }
}

TEST_F(CacheDirLayout, DefaultRootUnchanged) {
    const ScopedCacheEnv env(std::nullopt);
    const llrt::RunTimeOptions options;
    EXPECT_FALSE(options.is_cache_dir_specified());
    const char* home = std::getenv("HOME");
    const std::string expected = (home != nullptr && *home != '\0' && fs::exists(home))
                                     ? std::string(home) + "/.cache/tt-metal-cache/"
                                     : std::string("/tmp/tt-metal-cache/");
    EXPECT_EQ(get_cache_root(options), expected);
}

TEST_F(CacheDirLayout, BuildEnvPathsUnderCacheDir) {
    const ScopedCacheEnv env(root_.string());
    const llrt::RunTimeOptions options;
    const Hal hal(tt::ARCH::WORMHOLE_B0, false, false, 0, false);
    const JitDeviceConfig config{.hal = &hal, .arch = tt::ARCH::WORMHOLE_B0, .max_dfbs = 32};
    JitBuildEnv build_env;
    build_env.init(1, config, options, {});

    const std::string prefix = expected_cache_dir();
    const std::vector<std::string> paths = {
        build_env.get_out_kernel_root_path(),
        build_env.get_out_firmware_root_path(),
        // The streaming profiler's tu-id registry (JitBuildState::compile_one).
        build_env.get_out_root_path() + ".profiler_zone_tu_ids",
    };
    for (const auto& path : paths) {
        EXPECT_TRUE(path.starts_with(prefix)) << path << " is not under " << prefix;
    }
}

TEST_F(CacheDirLayout, CompiledProgramStaysUnderCacheDir) {
    ASSERT_EQ(run_child(root_), 0) << "child process failed (TT_METAL_CACHE=" << root_ << ")";

    std::vector<std::string> outside;
    int elfs = 0;
    for (const auto& entry : fs::recursive_directory_iterator(root_)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const fs::path rel = entry.path().lexically_relative(root_);
        if (*rel.begin() != "tt-metal-cache") {
            outside.push_back(rel.string());
            continue;
        }
        // tt-metal-cache/<build key>/kernels/...
        auto it = rel.begin();
        if (std::distance(rel.begin(), rel.end()) > 3 && *std::next(it, 2) == "kernels" &&
            entry.path().extension() == ".elf") {
            elfs++;
        }
    }
    std::string listing;
    for (std::size_t i = 0; i < outside.size() && i < 20; ++i) {
        listing += "  " + outside[i] + "\n";
    }
    EXPECT_TRUE(outside.empty()) << outside.size() << " files outside " << root_ / "tt-metal-cache"
                                 << " (first 20, relative to " << root_ << "):\n"
                                 << listing;
    EXPECT_GT(elfs, 0) << "no kernel ELF under " << root_ / "tt-metal-cache" / "*" / "kernels";
}

}  // namespace cache_dir_layout_test
}  // namespace tt::tt_metal
