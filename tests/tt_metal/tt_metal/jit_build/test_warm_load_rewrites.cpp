// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// A warm load (every kernel already in the kernel cache) must write nothing under the cache's
// kernels/ directory: not the .xip.elf next to each ELF (llrt memory::from_elf), not the
// generated headers and sources (jit_build genfiles). And the rewrites that are needed still
// happen: a .xip.elf older than its .elf, and a generated file whose content differs.
//
// The per-process binary cache (llrt get_cached_binary) cannot be cleared, so each load runs in
// a fresh process: the test binary re-executes itself with only WarmLoadChild.* selected, on a
// mock Blackhole (CONTIGUOUS_XIP loading, host-only JIT, no silicon) and a kernel cache of its own.

#include <gtest/gtest.h>

#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/kernel_types.hpp>
#include <tt-metalium/mesh_device.hpp>

#include "impl/program/program_impl.hpp"

namespace tt::tt_metal {
namespace warm_load_rewrites_test {

namespace fs = std::filesystem;

constexpr const char* kChildEnv = "TT_METAL_WARM_LOAD_CHILD";

struct FileStamp {
    std::uintmax_t size = 0;
    std::int64_t mtime_ns = 0;
    bool operator==(const FileStamp&) const = default;
};

// Absolute path -> stamp, for every regular file under a build key's kernels/ directory. With
// TT_METAL_CACHE=<cache> that is <cache>/tt-metal-cache<key>/kernels/ (the key is appended to
// <cache>/tt-metal-cache without a separator), so every directory of <cache> is looked into.
using Snapshot = std::map<std::string, FileStamp>;

std::int64_t mtime_ns(const fs::path& path) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) {
        return -1;
    }
    return static_cast<std::int64_t>(st.st_mtim.tv_sec) * 1'000'000'000 + st.st_mtim.tv_nsec;
}

Snapshot snapshot_kernels(const fs::path& cache_dir) {
    Snapshot snapshot;
    if (!fs::is_directory(cache_dir)) {
        return snapshot;
    }
    for (const auto& key : fs::directory_iterator(cache_dir)) {
        const fs::path kernels = key.path() / "kernels";
        if (!fs::is_directory(kernels)) {
            continue;
        }
        for (const auto& entry : fs::recursive_directory_iterator(kernels)) {
            if (entry.is_regular_file()) {
                snapshot[entry.path().string()] = {entry.file_size(), mtime_ns(entry.path())};
            }
        }
    }
    return snapshot;
}

std::string describe_changes(const Snapshot& before, const Snapshot& after) {
    std::string out;
    for (const auto& [path, stamp] : after) {
        auto it = before.find(path);
        if (it == before.end()) {
            out += "  added:   " + path + "\n";
        } else if (!(it->second == stamp)) {
            out += "  changed: " + path + "\n";
        }
    }
    for (const auto& [path, stamp] : before) {
        if (!after.contains(path)) {
            out += "  removed: " + path + "\n";
        }
    }
    return out;
}

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool is_linked_elf(const std::string& path) { return ends_with(path, ".elf") && !ends_with(path, ".xip.elf"); }

std::string read_bytes(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

std::set<std::string> file_names(const fs::path& dir) {
    std::set<std::string> names;
    for (const auto& entry : fs::directory_iterator(dir)) {
        names.insert(entry.path().filename().string());
    }
    return names;
}

// Runs WarmLoadChild.CompileBlankProgram in a fresh process of this binary, with CACHE_DIR as its
// TT_METAL_CACHE. Returns the child's exit status (0 on success).
int run_child(const fs::path& cache_dir) {
    const pid_t pid = fork();
    if (pid < 0) {
        return -1;
    }
    if (pid == 0) {
        ::setenv(kChildEnv, "1", 1);
        ::setenv("TT_METAL_CACHE", cache_dir.c_str(), 1);
        char exe[] = "/proc/self/exe";
        char filter[] = "--gtest_filter=WarmLoadChild.*";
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

class WarmLoadRewrites : public ::testing::Test {
protected:
    void SetUp() override {
        cache_dir_ = fs::temp_directory_path() / ("warm-load-" + std::to_string(::getpid()) + "-" +
                                                  ::testing::UnitTest::GetInstance()->current_test_info()->name());
        fs::remove_all(cache_dir_);
    }
    void TearDown() override {
        if (!HasFailure()) {
            std::error_code ec;
            fs::remove_all(cache_dir_, ec);
        }
    }

    // One fresh-process load; the first one of a test is the cold compile.
    Snapshot load() {
        EXPECT_EQ(run_child(cache_dir_), 0) << "child process failed (cache " << cache_dir_ << ")";
        return snapshot_kernels(cache_dir_);
    }

    std::string find_file(const Snapshot& snapshot, const std::string& suffix) {
        for (const auto& [path, stamp] : snapshot) {
            if (ends_with(path, suffix)) {
                return path;
            }
        }
        ADD_FAILURE() << "no file *" << suffix << " under " << cache_dir_;
        return {};
    }

    fs::path cache_dir_;
};

// The process a WarmLoadRewrites test runs: generate, build and load one program with two blank
// data-movement kernels and a blank compute kernel on a mock Blackhole.
TEST(WarmLoadChild, CompileBlankProgram) {
    const char* child = std::getenv(kChildEnv);
    if (child == nullptr || std::string(child) != "1") {
        GTEST_SKIP() << "only run by WarmLoadRewrites, in a child process";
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
        // Generates the kernels' files, builds them, and loads their ELFs (read_binaries).
        program.impl().compile(mesh.get());
        mesh->close();
    }
    experimental::disable_mock_mode();
}

TEST_F(WarmLoadRewrites, SecondLoadChangesNoKernelFile) {
    const Snapshot cold = load();
    ASSERT_FALSE(cold.empty()) << "the first load left no file under " << cache_dir_;
    const Snapshot warm = load();
    EXPECT_TRUE(cold == warm) << "a warm load changed files in the kernel cache:\n" << describe_changes(cold, warm);

    // tt-triage reads <elf>.xip.elf next to every loaded ELF; it must exist and be up to date.
    int elfs = 0;
    for (const auto& [path, stamp] : warm) {
        if (!is_linked_elf(path)) {
            continue;
        }
        elfs++;
        auto xip = warm.find(path + ".xip.elf");
        ASSERT_NE(xip, warm.end()) << "no .xip.elf for " << path;
        EXPECT_GE(xip->second.mtime_ns, stamp.mtime_ns) << path << ".xip.elf is older than its .elf";
    }
    EXPECT_GE(elfs, 5) << "expected the ELFs of 2 data-movement and 3 compute processors";
}

TEST_F(WarmLoadRewrites, TouchedElfRewritesXip) {
    const Snapshot cold = load();
    const std::string elf = find_file(cold, "/trisc0.elf");
    ASSERT_FALSE(elf.empty());
    const fs::path xip = elf + ".xip.elf";
    const std::string xip_bytes = read_bytes(xip);
    ASSERT_FALSE(xip_bytes.empty());
    const auto names = file_names(xip.parent_path());

    // As a relink does: the .elf becomes newer than its .xip.elf.
    fs::last_write_time(elf, fs::file_time_type::clock::now());
    ASSERT_GT(mtime_ns(elf), mtime_ns(xip));

    load();
    EXPECT_GE(mtime_ns(xip), mtime_ns(elf)) << "the .xip.elf of a touched .elf was not rewritten";
    EXPECT_EQ(read_bytes(xip), xip_bytes);
    EXPECT_EQ(file_names(xip.parent_path()), names) << "a temp file was left next to " << xip;
}

TEST_F(WarmLoadRewrites, ChangedHeaderIsRewritten) {
    const Snapshot cold = load();
    const std::string header = find_file(cold, "/defines_generated.h");
    ASSERT_FALSE(header.empty());
    const std::string original = read_bytes(header);
    ASSERT_FALSE(original.empty());
    {
        std::ofstream f(header, std::ios::binary | std::ios::trunc);
        f << "// changed by WarmLoadRewrites.ChangedHeaderIsRewritten\n";
    }

    load();
    EXPECT_EQ(read_bytes(header), original) << header << " was not rewritten";
}

}  // namespace warm_load_rewrites_test
}  // namespace tt::tt_metal
