// Copyright 2024 Ant Group Co., Ltd.
// Licensed under the Apache License, Version 2.0

#include <chrono>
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

  size_t n = 1 << 16;  // 1M

  // 双方构造输入：x, a, b
  std::vector<uint32_t> x(n);
  std::vector<uint32_t> a(n);
  std::vector<uint32_t> b(n);
  for (size_t i = 0; i < n; ++i) {
    x[i] = i;        // 双方 x 向量相同
    a[i] = i + 100;  // Rank 0 输入 a
    b[i] = i + 200;  // Rank 1 输入 b
  }

  // 设置输入
  spu::device::ColocatedIo cio(sctx.get());
  size_t rank = sctx->lctx()->Rank();

  // 设置 x 向量
  xt::xarray<uint32_t> x_array = xt::adapt(x);
  cio.hostSetVar(fmt::format("x-{}", rank), x_array);

  // 设置 a 向量（Rank 0）或 b 向量（Rank 1）
  if (rank == 0) {
    xt::xarray<uint32_t> a_array = xt::adapt(a);
    cio.hostSetVar("a-0", a_array);
  } else {
    xt::xarray<uint32_t> b_array = xt::adapt(b);
    cio.hostSetVar("b-1", b_array);
  }

  cio.sync();

  // 获取 secret shares
  auto sx0 = cio.deviceGetVar("x-0");
  auto sx1 = cio.deviceGetVar("x-1");
  auto sa = cio.deviceGetVar("a-0");
  auto sb = cio.deviceGetVar("b-1");
  auto start = std::chrono::steady_clock::now();
  // q = (x0 == x1)
  auto eq = hlo::Equal(sctx.get(), sx0, sx1);  // secret-bool

  // sum = a + b
  auto sum = hlo::Mul(sctx.get(), sa, sb);  // secret-int

  // masked = eq * (a + b)
  auto masked =
      hlo::Mul(sctx.get(), eq, sum);  // secret-int (only where x equal)

  // reduce_sum(masked)
  auto total = squirrel::ReduceSum(sctx.get(), masked, 0, false);

  // reveal
  auto pub = hlo::Cast(sctx.get(), total, spu::VIS_PUBLIC, total.dtype());
  auto end = std::chrono::steady_clock::now();
  std::cout << "Time: "
            << std::chrono::duration_cast<std::chrono::milliseconds>(end -
                                                                     start)
                   .count()
            << " ms" << std::endl;
  // 打印结果
  if (rank == 0) {
    auto result = hal::dump_public_as<uint32_t>(sctx.get(), pub)(0);
    std::cout << "Total sum of (a[i] + b[i]) where x[i] == x'[i]: " << result
              << std::endl;

    auto stats = sctx->lctx()->GetStats();
    auto MB = [](size_t bytes) {
      return static_cast<double>(bytes) / (1024 * 1024);
    };
    std::cout << "Sent: " << MB(stats->sent_bytes.load()) << " MB, "
              << "Received: " << MB(stats->recv_bytes.load()) << " MB, "
              << "Total: "
              << MB(stats->sent_bytes.load() + stats->recv_bytes.load())
              << " MB" << std::endl;
  }

  return 0;
}
