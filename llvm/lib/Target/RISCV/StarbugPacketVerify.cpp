//===- StarbugPacketVerify.cpp - Check emitted execute packets ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The packetizer refuses an unsafe group before it emits a hint. Bundle layout
// runs later and can split or drop those hints, and nothing after that point
// was checking the bytes that actually ship. This pass walks every remaining
// STARBUG_BUNDLE_HINT. It is on in debug builds and off in release builds.
// llc -run-pass=starbug-packet-verify runs it either way.
//
//===----------------------------------------------------------------------===//

#include "RISCV.h"
#include "RISCVSubtarget.h"
#include "StarbugVLIWConfig.h"
#include "StarbugVLIWIssueRules.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/InitializePasses.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ErrorHandling.h"

using namespace llvm;

#define DEBUG_TYPE "starbug-packet-verify"

#ifndef NDEBUG
static constexpr bool VerifyPacketsByDefault = true;
#else
static constexpr bool VerifyPacketsByDefault = false;
#endif

static cl::opt<bool> StarbugVerifyPackets(
    "starbug-verify-packets", cl::init(VerifyPacketsByDefault), cl::Hidden,
    cl::desc("Check every Starbug execute packet against the issue rules"));

namespace {

class StarbugPacketVerify : public MachineFunctionPass {
public:
  static char ID;

  StarbugPacketVerify() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return "Starbug packet verifier"; }

  bool runOnMachineFunction(MachineFunction &MF) override;
};

} // namespace

char StarbugPacketVerify::ID = 0;

INITIALIZE_PASS(StarbugPacketVerify, "starbug-packet-verify",
                "Starbug packet verifier", false, false)

bool llvm::starbugVerifyPacketsEnabled() { return StarbugVerifyPackets; }

FunctionPass *llvm::createStarbugPacketVerifyPass() {
  return new StarbugPacketVerify();
}

bool StarbugPacketVerify::runOnMachineFunction(MachineFunction &MF) {
  const auto &ST = MF.getSubtarget<RISCVSubtarget>();
  if (!ST.hasStarbugVLIW() || skipFunction(MF.getFunction()))
    return false;

  const auto *TRI = ST.getRegisterInfo();
  if (!TRI)
    return false;

  const RISCVVLIW::StarbugVLIWConfig Config =
      RISCVVLIW::StarbugVLIWConfig::fromCommandLine();
  if (std::optional<std::string> Err =
          RISCVVLIW::verifyStarbugPackets(MF, Config, *TRI))
    report_fatal_error(Twine(*Err));
  return false;
}
