// Copyright 2024 Ant Group Co., Ltd.
// Licensed under the Apache License, Version 2.0

#include <iostream>
#include <vector>

#include "experimental/squirrel/utils.h"
#include "libspu/device/io.h"
#include "libspu/kernel/hal/public_helper.h"
#include "libspu/kernel/hlo/basic_binary.h"
#include "libspu/kernel/hlo/casting.h"
#include "libspu/kernel/hlo/const.h"
#include "libspu/mpc/factory.h"
#include "utils.h"
#include "xtensor/xarray.hpp"
#include "xtensor/xio.hpp"
#include "yacl/crypto/rand/rand.h"

using namespace spu::kernel;
using namespace yacl::crypto;

int main(int argc, char** argv) {
  llvm::cl::ParseCommandLineOptions(argc, argv);
  auto sctx = MakeSPUContext();
  spu::mpc::Factory::RegisterProtocol(sctx.get(), sctx->lctx());

  size_t n = 1 << 24;
  std::vector<uint32_t> local_input(n);
  for (size_t i = 0; i < n; ++i) {
    local_input[i] = i;  // 使双方输入一样
  }
  spu::device::ColocatedIo cio(sctx.get());
  size_t rank = sctx->lctx()->Rank();
  xt::xarray<uint32_t> local_array = xt::adapt(local_input);
  cio.hostSetVar(fmt::format("input-{}", rank), local_array);
  cio.sync();

  auto a = cio.deviceGetVar("input-0");
  auto b = cio.deviceGetVar("input-1");
  auto start = std::chrono::steady_clock::now();

  auto eq = hlo::Equal(sctx.get(), a, b);  // secret-bool

  auto eq_sum =
      squirrel::ReduceSum(sctx.get(), eq, 0, false);  // 输出 secret-scalar

  // 6. Reveal：转为公开值
  auto pub_sum = hlo::Cast(sctx.get(), eq_sum, spu::VIS_PUBLIC, eq_sum.dtype());
  auto end = std::chrono::steady_clock::now();
  std::cout << "Time: "
            << std::chrono::duration_cast<std::chrono::milliseconds>(end -
                                                                     start)
                   .count()
            << " ms" << std::endl;
  // 7. Party 0 打印输出结果
  if (rank == 0) {
    auto count = hal::dump_public_as<uint32_t>(sctx.get(), pub_sum)(0);
    std::cout << "Equal positions count: " << count << " / " << n << std::endl;

    auto bytesToMB = [](size_t bytes) -> double {
      return static_cast<double>(bytes) / (1024 * 1024);
    };
    auto stats = sctx->lctx()->GetStats();
    std::cout << "Sent: " << bytesToMB(stats->sent_bytes.load()) << " MB, "
              << "Received: " << bytesToMB(stats->recv_bytes.load()) << " MB, "
              << "Total: "
              << bytesToMB(stats->sent_bytes.load() + stats->recv_bytes.load())
              << " MB" << std::endl;
  }

  return 0;
}
