//===- StarbugSuperblock.cpp - Starbug superblock scheduling ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Superblock scheduling for Starbug. A superblock is a trace of blocks with
// one entry and several exits, grown along edges at least as likely as
// -starbug-superblock-prob. The trace is list-scheduled as one region with
// the packet's lane and bank rules, and an operation whose cycle lands above
// a side exit moves into the block that holds that exit.
//
// Moves are upward only, and only for operations that cannot fault or stall:
// no store, no divide or square root, no side effects, no physical register
// the trace writes. A load stays put unless -starbug-superblock-speculate-loads
// is set and the address is in range for a reason that does not depend on the
// exit it would cross: a constant offset into an alloca, a sized global, or a
// dereferenceable argument, or a non-negative immediate into a fixed stack
// slot. A variable index stays pinned. The pass runs in SSA form, so a moved
// operation is correct in any dominating block; on the exit path its value is
// unused. Nothing moves below an exit and nothing enters the trace from the
// side, so no compensation code is needed. A hoisted load still waits for
// every earlier store on the trace.
//
// A hoisted value is live across every exit it crosses. Each crossing is
// charged against the same register budget the unroller uses, and a move is
// shortened to the exits that still have room.
//
// With -starbug-superblock-taildup-budget, a hot trace that stops at a side
// entrance first gets a private copy of its tail: from the first block with
// another predecessor to the end of the trace, each block is duplicated into
// the on-trace predecessor (after splitting the hot edge if that predecessor
// branches). The copied instructions are charged to a per-function budget.
//
//===----------------------------------------------------------------------===//

#include "RISCV.h"
#include "RISCVInstrInfo.h"
#include "RISCVSubtarget.h"
#include "StarbugVLIWConfig.h"
#include "StarbugVLIWIssueRules.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Analysis/Loads.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MBFIWrapper.h"
#include "llvm/CodeGen/PseudoSourceValue.h"
#include "llvm/CodeGen/MachineBlockFrequencyInfo.h"
#include "llvm/CodeGen/MachineBranchProbabilityInfo.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TailDuplicator.h"
#include "llvm/CodeGen/TargetSchedule.h"
#include "llvm/InitializePasses.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <limits>

using namespace llvm;
using namespace llvm::RISCVVLIW;

#define DEBUG_TYPE "starbug-superblock"
#define STARBUG_SUPERBLOCK_NAME "Starbug superblock scheduler"

STATISTIC(NumSuperblocks, "Superblocks of two or more blocks formed");
STATISTIC(NumHoisted, "Operations moved above a side exit");
STATISTIC(NumExitsCrossed, "Side exits crossed by moved operations");
STATISTIC(NumPressureClamped,
          "Moves shortened by the register-pressure budget");
STATISTIC(NumTailDupBlocks, "Blocks duplicated to remove side entrances");
STATISTIC(NumTailDupInstrs, "Instructions copied by tail duplication");

namespace {

enum class StopReason {
  End,
  LowProbability,
  Visited,
  SideEntrance,
  BackEdge,
  LoopBoundary,
  IfConvertible,
  Unanalyzable,
  MaxBlocks,
};

enum class SpecBlock { None, Load, Store, Div, Other };

struct Trace {
  SmallVector<MachineBasicBlock *, 8> Blocks;
  // Stay[I] is the probability of going from Blocks[I] to Blocks[I + 1].
  SmallVector<double, 8> Stay;
};

struct Node {
  MachineInstr *MI = nullptr;
  unsigned Home = 0;
  bool Pinned = true;
  bool IsAnchor = false;
  OpClass Class = OpClass::Any;
  SmallVector<std::pair<unsigned, unsigned>, 4> Succs; // (node, latency)
  unsigned NumPreds = 0;
  unsigned Earliest = 0;
  unsigned Cycle = std::numeric_limits<unsigned>::max();
  double Priority = 0.0;
};

struct Move {
  MachineInstr *MI;
  unsigned From;
  unsigned To;
};

struct FunctionStats {
  unsigned Blocks = 0;
  unsigned Traces = 0;
  unsigned TraceBlocks = 0;
  unsigned TracesTooLarge = 0;
  double Weighted = 0.0;
  double WeightedInTraces = 0.0;
  double WeightedInTracesTailDup = 0.0;
  // Only blocks after a trace's head hold work that can move up.
  double WeightedBelowHead = 0.0;
  double WeightedBelowHeadTailDup = 0.0;
  unsigned InstrCount = 0;
  DenseMap<unsigned, unsigned> Stops;
  unsigned Speculable = 0;
  unsigned SpeculableLoad = 0;
  unsigned BlockedLoad = 0;
  unsigned BlockedStore = 0;
  unsigned BlockedDiv = 0;
  unsigned BlockedOther = 0;
  unsigned Hoistable = 0;
};

class StarbugSuperblock : public MachineFunctionPass {
public:
  static char ID;

  StarbugSuperblock() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override;

  // Tail duplication changes the CFG. Edge splitting keeps the loop info
  // current; block frequencies are recomputed for this pass only.
  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<MachineBranchProbabilityInfoWrapperPass>();
    AU.addRequired<MachineBlockFrequencyInfoWrapperPass>();
    AU.addRequired<MachineLoopInfoWrapperPass>();
    AU.addPreserved<MachineLoopInfoWrapperPass>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  StringRef getPassName() const override { return STARBUG_SUPERBLOCK_NAME; }

private:
  const RISCVInstrInfo *TII = nullptr;
  const TargetRegisterInfo *TRI = nullptr;
  MachineRegisterInfo *MRI = nullptr;
  const MachineBranchProbabilityInfo *MBPI = nullptr;
  MachineBlockFrequencyInfo *MBFI = nullptr;
  MachineLoopInfo *MLI = nullptr;
  TargetSchedModel SchedModel;
  StarbugVLIWConfig Config;

  StopReason nextBlock(MachineBasicBlock *Cur, const Trace &T,
                       const DenseSet<MachineBasicBlock *> &Taken,
                       bool AllowSideEntrance, MachineBasicBlock *&Next,
                       double &Prob) const;
  void formTraces(MachineFunction &MF, bool AllowSideEntrance,
                  SmallVectorImpl<Trace> &Traces,
                  DenseMap<unsigned, unsigned> *Stops) const;

  bool canDuplicate(MachineBasicBlock &MBB) const;
  bool removeSideEntrances(MachineFunction &MF);

  bool isInBoundsLoad(const MachineInstr &MI) const;
  SpecBlock whyNotSpeculable(const MachineInstr &MI,
                             const DenseSet<MCRegister> &TraceDefs) const;
  bool scheduleTrace(const Trace &T, SmallVectorImpl<Move> &Moves,
                     FunctionStats *Stats);
  void materialize(const Trace &T, ArrayRef<Move> Moves);
};

} // namespace

char StarbugSuperblock::ID = 0;

INITIALIZE_PASS_BEGIN(StarbugSuperblock, "starbug-superblock-sched",
                      STARBUG_SUPERBLOCK_NAME, false, false)
INITIALIZE_PASS_DEPENDENCY(MachineBranchProbabilityInfoWrapperPass)
INITIALIZE_PASS_DEPENDENCY(MachineBlockFrequencyInfoWrapperPass)
INITIALIZE_PASS_DEPENDENCY(MachineLoopInfoWrapperPass)
INITIALIZE_PASS_END(StarbugSuperblock, "starbug-superblock-sched",
                    STARBUG_SUPERBLOCK_NAME, false, false)

FunctionPass *llvm::createStarbugSuperblockPass() {
  return new StarbugSuperblock();
}

static bool isFPRegClass(const TargetRegisterClass *RC) {
  return RISCV::FPR16RegClass.hasSubClassEq(RC) ||
         RISCV::FPR32RegClass.hasSubClassEq(RC) ||
         RISCV::FPR64RegClass.hasSubClassEq(RC) ||
         RISCV::FPR128RegClass.hasSubClassEq(RC);
}

// Pseudos that do not occupy an issue slot. COPY does: it is a move.
static bool consumesIssueSlot(const MachineInstr &MI) {
  switch (MI.getOpcode()) {
  case TargetOpcode::EXTRACT_SUBREG:
  case TargetOpcode::INSERT_SUBREG:
  case TargetOpcode::SUBREG_TO_REG:
  case TargetOpcode::REG_SEQUENCE:
  case TargetOpcode::IMPLICIT_DEF:
  case TargetOpcode::KILL:
  case TargetOpcode::CFI_INSTRUCTION:
  case TargetOpcode::EH_LABEL:
    return false;
  default:
    return !MI.isDebugInstr();
  }
}

static unsigned countInstrs(const MachineBasicBlock &MBB) {
  unsigned N = 0;
  for (const MachineInstr &MI : MBB)
    if (!MI.isDebugInstr() && !MI.isPHI() && consumesIssueSlot(MI))
      ++N;
  return N;
}

static bool isIntDivRem(unsigned Opcode) {
  switch (Opcode) {
  case RISCV::DIV:
  case RISCV::DIVU:
  case RISCV::DIVW:
  case RISCV::DIVUW:
  case RISCV::REM:
  case RISCV::REMU:
  case RISCV::REMW:
  case RISCV::REMUW:
    return true;
  default:
    return false;
  }
}

// One arm of a shape StarbugVLIWPacketizer::predicateBranches can if-convert:
// a single successor and at most eight operations.
static bool isSmallArm(const MachineBasicBlock &MBB) {
  return MBB.succ_size() == 1 && countInstrs(MBB) <= 8;
}

static bool isIfConvertible(const MachineBasicBlock &OnTrace,
                            const MachineBasicBlock &OffTrace) {
  // Triangle with the on-trace block as the conditional body.
  if (isSmallArm(OnTrace) && OnTrace.isSuccessor(&OffTrace))
    return true;
  // Diamond.
  if (isSmallArm(OnTrace) && isSmallArm(OffTrace) &&
      OffTrace.pred_size() == 1 &&
      *OnTrace.succ_begin() == *OffTrace.succ_begin())
    return true;
  return false;
}

StopReason StarbugSuperblock::nextBlock(
    MachineBasicBlock *Cur, const Trace &T,
    const DenseSet<MachineBasicBlock *> &Taken, bool AllowSideEntrance,
    MachineBasicBlock *&Next, double &Prob) const {
  Next = nullptr;
  if (Cur->succ_empty())
    return StopReason::End;
  if (T.Blocks.size() >= Config.Superblock.MaxTraceBlocks)
    return StopReason::MaxBlocks;

  MachineBasicBlock *TBB = nullptr;
  MachineBasicBlock *FBB = nullptr;
  SmallVector<MachineOperand, 4> Cond;
  if (TII->analyzeBranch(*Cur, TBB, FBB, Cond, /*AllowModify=*/false))
    return StopReason::Unanalyzable;

  MachineBasicBlock *Best = nullptr;
  BranchProbability BestProb = BranchProbability::getZero();
  for (MachineBasicBlock *Succ : Cur->successors()) {
    BranchProbability P = MBPI->getEdgeProbability(Cur, Succ);
    if (!Best || P > BestProb) {
      Best = Succ;
      BestProb = P;
    }
  }
  Prob = static_cast<double>(BestProb.getNumerator()) /
         static_cast<double>(BestProb.getDenominator());
  if (Prob < Config.Superblock.ProbThreshold)
    return StopReason::LowProbability;
  if (Best->isEHPad() || Best->hasAddressTaken() ||
      Best->isInlineAsmBrIndirectTarget())
    return StopReason::Unanalyzable;

  const MachineLoop *CurLoop = MLI->getLoopFor(Cur);
  if (CurLoop && CurLoop->getHeader() == Best)
    return StopReason::BackEdge;
  // Entering an inner loop, a single-block loop the pipeliner may have
  // produced, or leaving the loop would change how often a moved operation
  // runs.
  if (MLI->getLoopFor(Best) != CurLoop)
    return StopReason::LoopBoundary;
  if (Taken.contains(Best) || is_contained(T.Blocks, Best))
    return StopReason::Visited;
  if (Best->pred_size() != 1 && !AllowSideEntrance)
    return StopReason::SideEntrance;
  if (!Config.Superblock.IncludeIfConvertible && Cur->succ_size() == 2) {
    MachineBasicBlock *Other = *Cur->succ_begin() == Best
                                   ? *std::next(Cur->succ_begin())
                                   : *Cur->succ_begin();
    if (Other != Best && isIfConvertible(*Best, *Other))
      return StopReason::IfConvertible;
  }

  Next = Best;
  return StopReason::End;
}

void StarbugSuperblock::formTraces(MachineFunction &MF, bool AllowSideEntrance,
                                   SmallVectorImpl<Trace> &Traces,
                                   DenseMap<unsigned, unsigned> *Stops) const {
  SmallVector<MachineBasicBlock *, 32> Order;
  for (MachineBasicBlock &MBB : MF)
    Order.push_back(&MBB);
  llvm::stable_sort(Order, [&](MachineBasicBlock *A, MachineBasicBlock *B) {
    return MBFI->getBlockFreq(A) > MBFI->getBlockFreq(B);
  });

  DenseSet<MachineBasicBlock *> Taken;
  for (MachineBasicBlock *Seed : Order) {
    if (Taken.contains(Seed) || Seed->isEHPad())
      continue;
    Trace T;
    T.Blocks.push_back(Seed);
    Taken.insert(Seed);
    MachineBasicBlock *Cur = Seed;
    while (true) {
      MachineBasicBlock *Next = nullptr;
      double Prob = 0.0;
      StopReason Why =
          nextBlock(Cur, T, Taken, AllowSideEntrance, Next, Prob);
      if (!Next) {
        if (Stops && T.Blocks.size() > 0)
          ++(*Stops)[static_cast<unsigned>(Why)];
        break;
      }
      T.Stay.push_back(Prob);
      T.Blocks.push_back(Next);
      Taken.insert(Next);
      Cur = Next;
    }
    if (T.Blocks.size() > 1)
      Traces.push_back(std::move(T));
  }
}

bool StarbugSuperblock::canDuplicate(MachineBasicBlock &MBB) const {
  if (MBB.isEHPad() || MBB.hasAddressTaken() ||
      MBB.isInlineAsmBrIndirectTarget() || MBB.isSuccessor(&MBB))
    return false;
  MachineBasicBlock *TBB = nullptr;
  MachineBasicBlock *FBB = nullptr;
  SmallVector<MachineOperand, 4> Cond;
  if (TII->analyzeBranch(MBB, TBB, FBB, Cond, /*AllowModify=*/false) &&
      MBB.canFallThrough())
    return false;
  for (const MachineInstr &MI : MBB)
    if (MI.isNotDuplicable() || MI.isConvergent())
      return false;
  return true;
}

bool StarbugSuperblock::removeSideEntrances(MachineFunction &MF) {
  SmallVector<Trace, 8> Traces;
  formTraces(MF, /*AllowSideEntrance=*/true, Traces, nullptr);

  MBFIWrapper MBFIW(*MBFI);
  TailDuplicator TD;
  TD.initMF(MF, /*PreRegAlloc=*/true, MBPI, &MBFIW, /*PSI=*/nullptr,
            /*LayoutMode=*/false);

  const unsigned Budget = Config.Superblock.TailDupBudget;
  unsigned Used = 0;
  bool Changed = false;
  for (const Trace &T : Traces) {
    unsigned First = 1;
    while (First < T.Blocks.size() && T.Blocks[First]->pred_size() == 1)
      ++First;
    if (First == T.Blocks.size())
      continue;
    // The whole tail is copied or none of it: once one block has a private
    // copy, the next block gains that copy as a second predecessor.
    unsigned Cost = 0;
    bool Legal = true;
    for (unsigned B = First; B < T.Blocks.size(); ++B) {
      Cost += countInstrs(*T.Blocks[B]);
      Legal &= canDuplicate(*T.Blocks[B]);
    }
    if (!Legal || Used + Cost > Budget)
      continue;

    MachineBasicBlock *Pred = T.Blocks[First - 1];
    for (unsigned B = First; B < T.Blocks.size(); ++B) {
      MachineBasicBlock *Tail = T.Blocks[B];
      if (llvm::count(Pred->successors(), Tail) != 1)
        break;
      MachineBasicBlock *Into = Pred;
      if (Pred->succ_size() > 1) {
        Into = Pred->SplitCriticalEdge(Tail, *this);
        if (!Into)
          break;
      }
      // tailDuplicate skips a predecessor that falls through to the block
      // and may merge the block into its layout predecessor; both are layout
      // heuristics. Naming the block itself as the layout predecessor turns
      // both off (it is never its own successor, see canDuplicate).
      SmallVector<MachineBasicBlock *, 1> Candidates = {Into};
      SmallVector<MachineBasicBlock *, 1> Duplicated;
      if (!TD.tailDuplicateAndUpdate(/*IsSimple=*/false, Tail,
                                     /*ForcedLayoutPred=*/Tail, &Duplicated,
                                     nullptr, &Candidates) ||
          !is_contained(Duplicated, Into))
        break;
      const unsigned N = countInstrs(*Tail);
      Used += N;
      NumTailDupInstrs += N;
      ++NumTailDupBlocks;
      Changed = true;
      LLVM_DEBUG(dbgs() << "starbug-superblock: duplicated "
                        << printMBBReference(*Tail) << " into "
                        << printMBBReference(*Into) << " (" << N
                        << " instrs)\n");
      Pred = Into;
    }
  }
  if (Changed)
    MBFI->calculate(MF, *MBPI, *MLI);
  return Changed;
}

// A load may cross an exit only when every byte it touches is dereferenceable
// on every path, not merely on the path that reaches the load today. The
// query below passes no context instruction, so a fact that holds only after
// the branch (an assume, a dominating bounds check) does not count. A
// variable index has no constant offset and fails the same query.
bool StarbugSuperblock::isInBoundsLoad(const MachineInstr &MI) const {
  if (!Config.Superblock.SpeculateLoads || !MI.mayLoad() || MI.mayStore() ||
      MI.hasOrderedMemoryRef() || MI.getNumMemOperands() != 1)
    return false;
  const MachineMemOperand *MMO = MI.memoperands().front();
  if (!MMO->isLoad() || MMO->isStore() || MMO->isVolatile() || MMO->isAtomic() ||
      !MMO->getSize().hasValue() || MMO->getSize().getValue().isScalable())
    return false;
  const uint64_t Width = MMO->getSize().getValue().getFixedValue();
  const Align RefAlign = MMO->getAlign();
  // A misaligned access can trap on this machine even when the bytes exist.
  if (Width == 0 || (Width & (Width - 1)) != 0 || RefAlign.value() < Width)
    return false;

  if (const Value *V = MMO->getValue()) {
    const int64_t Off = MMO->getOffset();
    if (Off < 0)
      return false;
    const DataLayout &DL = MI.getMF()->getDataLayout();
    const unsigned Bits = DL.getIndexSizeInBits(MMO->getAddrSpace());
    if (Bits == 0 || Bits > 64)
      return false;
    const uint64_t OffU = static_cast<uint64_t>(Off);
    if (Width > std::numeric_limits<uint64_t>::max() - OffU)
      return false;
    if (Bits < 64 && OffU + Width >= (uint64_t(1) << Bits))
      return false;
    if (OffU % RefAlign.value() != 0)
      return false;
    const APInt Need(Bits, OffU + Width);
    return isDereferenceableAndAlignedPointer(V, RefAlign, Need, DL,
                                               /*CtxI=*/nullptr,
                                               /*AC=*/nullptr, /*DT=*/nullptr);
  }

  const auto *FS =
      dyn_cast_or_null<FixedStackPseudoSourceValue>(MMO->getPseudoValue());
  if (!FS)
    return false;
  const MachineFrameInfo &MFI = MI.getMF()->getFrameInfo();
  const int FI = FS->getFrameIndex();
  if (MFI.isDeadObjectIndex(FI) || MFI.isVariableSizedObjectIndex(FI))
    return false;
  bool BaseIsFI = false;
  bool FoundImm = false;
  int64_t Imm = 0;
  for (const MachineOperand &MO : MI.operands()) {
    if (MO.isFI() && MO.getIndex() == FI)
      BaseIsFI = true;
    if (MO.isImm()) {
      if (FoundImm)
        return false;
      Imm = MO.getImm();
      FoundImm = true;
    }
  }
  if (!BaseIsFI || !FoundImm || Imm < 0)
    return false;
  const int64_t MmoOff = MMO->getOffset();
  if (MmoOff < 0 || (MmoOff != 0 && MmoOff != Imm))
    return false;
  const int64_t Disp = Imm == 0 ? MmoOff : Imm;
  const int64_t ObjSize = MFI.getObjectSize(FI);
  if (ObjSize <= 0 || Disp > ObjSize ||
      static_cast<uint64_t>(ObjSize - Disp) < Width)
    return false;
  if (static_cast<uint64_t>(Disp) % RefAlign.value() != 0)
    return false;
  return MFI.getObjectAlign(FI) >= RefAlign;
}

SpecBlock StarbugSuperblock::whyNotSpeculable(
    const MachineInstr &MI, const DenseSet<MCRegister> &TraceDefs) const {
  const bool ProvenLoad = isInBoundsLoad(MI);
  if (MI.mayLoad() && !ProvenLoad)
    return SpecBlock::Load;
  if (MI.mayStore())
    return SpecBlock::Store;
  const OpClass Class = classifyOpClass(MI, Config.Scheduler.PacketizeFP);
  if (isIntDivRem(MI.getOpcode()) || Class == OpClass::FPUDivSqrt)
    return SpecBlock::Div;
  if (MI.isPHI() || MI.isTerminator() || MI.isCall() || MI.isInlineAsm() ||
      MI.isMetaInstruction() || MI.isPosition() || MI.isConvergent() ||
      MI.hasUnmodeledSideEffects() || MI.mayRaiseFPException() ||
      Class == OpClass::CSR || Class == OpClass::Branch)
    return SpecBlock::Other;
  // isSafeToMove rejects a load once any store has been seen. The trace DAG
  // already keeps a proven load behind every earlier store, so that check
  // would pin it again.
  bool SawStore = true;
  if (!ProvenLoad && !MI.isSafeToMove(SawStore))
    return SpecBlock::Other;

  unsigned NumDefs = 0;
  for (const MachineOperand &MO : MI.operands()) {
    if (MO.isRegMask())
      return SpecBlock::Other;
    if (!MO.isReg() || !MO.getReg())
      continue;
    const Register Reg = MO.getReg();
    if (MO.isDef()) {
      if (!Reg.isVirtual() || MO.getSubReg())
        return SpecBlock::Other;
      ++NumDefs;
      continue;
    }
    if (Reg.isVirtual())
      continue;
    // x0, frm and the like: reserved, and not written anywhere on the trace.
    if (!MRI->isReserved(Reg) || TraceDefs.contains(Reg.asMCReg()))
      return SpecBlock::Other;
  }
  return NumDefs == 1 ? SpecBlock::None : SpecBlock::Other;
}

bool StarbugSuperblock::scheduleTrace(const Trace &T,
                                      SmallVectorImpl<Move> &Moves,
                                      FunctionStats *Stats) {
  const unsigned NumBlocks = T.Blocks.size();
  const unsigned LastBlock = NumBlocks - 1;

  DenseSet<MCRegister> TraceDefs;
  for (MachineBasicBlock *MBB : T.Blocks)
    for (MachineInstr &MI : *MBB)
      for (const MachineOperand &MO : MI.operands()) {
        if (MO.isReg() && MO.isDef() && MO.getReg().isPhysical())
          for (MCRegAliasIterator AI(MO.getReg(), TRI, true); AI.isValid();
               ++AI)
            TraceDefs.insert(*AI);
        // A call's clobbers make every physical register it does not
        // preserve unusable for a moved operation.
        if (MO.isRegMask())
          for (unsigned R : MRI->getReservedRegs().set_bits())
            if (MO.clobbersPhysReg(MCRegister(R)))
              TraceDefs.insert(MCRegister(R));
      }

  SmallVector<Node, 64> Nodes;
  DenseMap<const MachineInstr *, unsigned> NodeOf;
  SmallVector<int, 8> Anchor(NumBlocks, -1);
  for (unsigned B = 0; B < NumBlocks; ++B) {
    for (MachineInstr &MI : *T.Blocks[B]) {
      if (MI.isDebugInstr() || MI.isPHI())
        continue;
      Node N;
      N.MI = &MI;
      N.Home = B;
      N.Class = classifyOpClass(MI, Config.Scheduler.PacketizeFP);
      if (MI.isTerminator() && Anchor[B] < 0) {
        Anchor[B] = Nodes.size();
        N.IsAnchor = true;
      }
      if (B > 0) {
        const SpecBlock Why = whyNotSpeculable(MI, TraceDefs);
        N.Pinned = Why != SpecBlock::None;
        if (Stats && !MI.isTerminator() && consumesIssueSlot(MI)) {
          switch (Why) {
          case SpecBlock::None:
            ++Stats->Speculable;
            if (MI.mayLoad())
              ++Stats->SpeculableLoad;
            break;
          case SpecBlock::Load:
            ++Stats->BlockedLoad;
            break;
          case SpecBlock::Store:
            ++Stats->BlockedStore;
            break;
          case SpecBlock::Div:
            ++Stats->BlockedDiv;
            break;
          case SpecBlock::Other:
            ++Stats->BlockedOther;
            break;
          }
        }
      }
      NodeOf[&MI] = Nodes.size();
      Nodes.push_back(std::move(N));
    }
    // A block that falls through without a branch has no exit. A node with
    // no instruction stands in for that boundary.
    if (B < LastBlock && Anchor[B] < 0) {
      Node N;
      N.Home = B;
      N.IsAnchor = true;
      Anchor[B] = Nodes.size();
      Nodes.push_back(std::move(N));
    }
  }
  if (Nodes.size() > Config.Superblock.MaxTraceInstrs) {
    if (Stats)
      ++Stats->TracesTooLarge;
    return false;
  }

  auto AddEdge = [&](unsigned From, unsigned To, unsigned Lat) {
    if (From == To)
      return;
    Nodes[From].Succs.push_back({To, Lat});
    ++Nodes[To].NumPreds;
  };

  int LastStore = -1;
  int LastBarrier = -1;
  SmallVector<unsigned, 16> LoadsSinceStore;
  for (unsigned I = 0, E = Nodes.size(); I < E; ++I) {
    Node &N = Nodes[I];
    if (!N.MI) {
      if (N.Home > 0)
        AddEdge(Anchor[N.Home - 1], I, 0);
      continue;
    }
    MachineInstr &MI = *N.MI;

    for (unsigned OpIdx = 0, OE = MI.getNumOperands(); OpIdx < OE; ++OpIdx) {
      const MachineOperand &MO = MI.getOperand(OpIdx);
      if (!MO.isReg() || !MO.isUse() || !MO.getReg().isVirtual())
        continue;
      MachineInstr *Def = MRI->getVRegDef(MO.getReg());
      auto It = Def ? NodeOf.find(Def) : NodeOf.end();
      if (It == NodeOf.end())
        continue;
      const int DefIdx =
          Def->findRegisterDefOperandIdx(MO.getReg(), /*TRI=*/nullptr);
      const unsigned Lat =
          DefIdx >= 0 ? SchedModel.computeOperandLatency(
                            Def, DefIdx, &MI, OpIdx)
                      : SchedModel.computeInstrLatency(Def);
      AddEdge(It->second, I, Lat);
    }

    // Volatile asm (a cycle-counter read, say) and calls are barriers: work
    // after one never moves above it, even when the dataflow would allow it.
    if (LastBarrier >= 0)
      AddEdge(LastBarrier, I, 0);
    if (MI.isCall() || MI.hasUnmodeledSideEffects() || MI.isInlineAsm())
      LastBarrier = I;

    if (MI.mayStore() || MI.hasOrderedMemoryRef() || MI.isCall() ||
        MI.hasUnmodeledSideEffects()) {
      if (LastStore >= 0)
        AddEdge(LastStore, I, 0);
      for (unsigned L : LoadsSinceStore)
        AddEdge(L, I, 0);
      LoadsSinceStore.clear();
      LastStore = I;
    } else if (MI.mayLoad()) {
      if (LastStore >= 0)
        AddEdge(LastStore, I, 0);
      LoadsSinceStore.push_back(I);
    }

    // Nothing sinks below the exit of its own block. A dummy anchor sits
    // after its block's operations, so the edge still points forward.
    if (N.Home < LastBlock && !MI.isTerminator())
      AddEdge(I, Anchor[N.Home], 0);
    // A second terminator (the jump after a conditional branch) follows its
    // block's exit.
    if (MI.isTerminator() && !N.IsAnchor && N.Home < LastBlock)
      AddEdge(Anchor[N.Home], I, 1);
    // Exits stay in order, one per packet. A pinned operation starts after
    // the previous exit has issued.
    if (N.Home > 0 && (N.Pinned || MI.isTerminator())) {
      const bool PrevIsBranch = Nodes[Anchor[N.Home - 1]].MI != nullptr;
      AddEdge(Anchor[N.Home - 1], I, PrevIsBranch ? 1 : 0);
    }
  }

  // Exit weights. Reach[B] is the probability of arriving at block B.
  SmallVector<double, 8> Reach(NumBlocks, 1.0);
  for (unsigned B = 1; B < NumBlocks; ++B)
    Reach[B] = Reach[B - 1] * T.Stay[B - 1];
  SmallVector<double, 8> ExitWeight(NumBlocks, 0.0);
  for (unsigned B = 0; B < LastBlock; ++B)
    ExitWeight[B] = Reach[B] * (1.0 - T.Stay[B]);
  ExitWeight[LastBlock] = Reach[LastBlock];

  // Program order is a topological order of this graph, so heights are one
  // backward sweep per exit.
  const int Unreachable = -1;
  SmallVector<int, 64> Height(Nodes.size());
  for (unsigned B = 0; B < NumBlocks; ++B) {
    const bool Final = B == LastBlock;
    for (int I = Nodes.size() - 1; I >= 0; --I) {
      int H = Unreachable;
      if (!Final && I == Anchor[B])
        H = 0;
      else if (Final)
        H = 0;
      for (auto [S, Lat] : Nodes[I].Succs)
        if (Height[S] != Unreachable)
          H = std::max(H, Height[S] + static_cast<int>(Lat));
      Height[I] = H;
    }
    for (unsigned I = 0, E = Nodes.size(); I < E; ++I)
      if (Height[I] != Unreachable)
        Nodes[I].Priority += ExitWeight[B] * (Height[I] + 1);
  }

  // Cycle-driven list schedule. On-trace work fills a packet first; an
  // operation that would land above its own block only takes a lane that is
  // left over.
  SmallVector<unsigned, 64> Ready;
  for (unsigned I = 0, E = Nodes.size(); I < E; ++I)
    if (Nodes[I].NumPreds == 0)
      Ready.push_back(I);

  unsigned Scheduled = 0;
  unsigned AnchorsIssued = 0;
  for (unsigned Cycle = 0; Scheduled < Nodes.size(); ++Cycle) {
    if (Cycle > 16 * Nodes.size() + 64)
      return false;
    // Operations issued in this cycle land in the first block whose exit has
    // not issued yet.
    const unsigned CurBlock = AnchorsIssued;
    SmallVector<unsigned, 8> UsedLanes;
    SmallVector<MachineInstr *, 8> Mems;
    SmallVector<unsigned, 8> Issued;

    // A zero-latency edge lets a successor join the same packet, so keep
    // picking until nothing more fits this cycle.
    for (bool Progress = true; Progress;) {
      Progress = false;
      SmallVector<unsigned, 16> Cands;
      for (unsigned I : Ready)
        if (Nodes[I].Earliest <= Cycle)
          Cands.push_back(I);
      llvm::stable_sort(Cands, [&](unsigned A, unsigned B) {
        const bool SpecA = Nodes[A].Home > CurBlock;
        const bool SpecB = Nodes[B].Home > CurBlock;
        if (SpecA != SpecB)
          return !SpecA;
        if (Nodes[A].Priority != Nodes[B].Priority)
          return Nodes[A].Priority > Nodes[B].Priority;
        return A < B;
      });

      for (unsigned I : Cands) {
        Node &N = Nodes[I];
        // The exits after this block's wait for the next cycle.
        if (N.IsAnchor && N.Home != CurBlock)
          continue;
        if (N.MI && consumesIssueSlot(*N.MI)) {
          int Lane = -1;
          for (unsigned L = (Config.Scheduler.ReserveLane0ForAny ? 1 : 0);
               L < Config.maxBundleWidth(); ++L)
            if (Config.isLaneLegal(L, N.Class) &&
                !is_contained(UsedLanes, L)) {
              Lane = L;
              break;
            }
          if (Lane < 0 && Config.isLaneLegal(0, N.Class) &&
              !is_contained(UsedLanes, 0u))
            Lane = 0;
          if (Lane < 0)
            continue;
          if ((N.MI->mayLoad() || N.MI->mayStore()) &&
              !memoryBanksAllow(Mems, *N.MI, Config.Bank1Skew))
            continue;
          UsedLanes.push_back(Lane);
          if (N.MI->mayLoad() || N.MI->mayStore())
            Mems.push_back(N.MI);
        }
        N.Cycle = Cycle;
        Issued.push_back(I);
        llvm::erase(Ready, I);
        ++Scheduled;
        for (auto [S, Lat] : N.Succs) {
          Nodes[S].Earliest = std::max(Nodes[S].Earliest, Cycle + Lat);
          if (--Nodes[S].NumPreds == 0)
            Ready.push_back(S);
        }
        Progress = true;
        // Re-rank: a newly ready node may outrank what is left.
        break;
      }
    }

    for (unsigned I : Issued)
      if (Nodes[I].IsAnchor && Nodes[I].Home < LastBlock)
        ++AnchorsIssued;
  }

  // Map each cycle back to a block, then apply the register budget in
  // program order so a value never lands below an operand it reads.
  SmallVector<unsigned, 8> AnchorCycle(NumBlocks,
                                       std::numeric_limits<unsigned>::max());
  for (unsigned B = 0; B < LastBlock; ++B)
    AnchorCycle[B] = Nodes[Anchor[B]].Cycle;
  auto BlockAt = [&](unsigned Cycle) {
    for (unsigned B = 0; B < LastBlock; ++B)
      if (Cycle <= AnchorCycle[B])
        return B;
    return LastBlock;
  };

  // Live[B][0] and Live[B][1]: integer and FP values live across exit B.
  SmallVector<std::array<unsigned, 2>, 8> Live(NumBlocks, {0, 0});
  DenseMap<MachineBasicBlock *, unsigned> BlockIdx;
  for (unsigned B = 0; B < NumBlocks; ++B)
    BlockIdx[T.Blocks[B]] = B;
  DenseSet<Register> Seen;
  auto ClassOf = [&](Register R) {
    return isFPRegClass(MRI->getRegClass(R)) ? 1u : 0u;
  };
  auto Span = [&](Register R, int &DefB, unsigned &LastUse) {
    DefB = -1;
    if (MachineInstr *Def = MRI->getVRegDef(R)) {
      auto It = BlockIdx.find(Def->getParent());
      if (It != BlockIdx.end())
        DefB = It->second;
    }
    LastUse = 0;
    for (MachineInstr &Use : MRI->use_nodbg_instructions(R)) {
      auto It = BlockIdx.find(Use.getParent());
      // A use off the trace, or by a PHI, keeps the value live to the end.
      if (It == BlockIdx.end() || Use.isPHI()) {
        LastUse = NumBlocks;
        return;
      }
      LastUse = std::max(LastUse, It->second);
    }
  };
  for (unsigned B = 0; B < NumBlocks; ++B)
    for (MachineInstr &MI : *T.Blocks[B])
      for (const MachineOperand &MO : MI.operands()) {
        if (!MO.isReg() || !MO.getReg().isVirtual() || MO.isDebug())
          continue;
        const Register R = MO.getReg();
        if (!Seen.insert(R).second)
          continue;
        int DefB;
        unsigned LastUse;
        Span(R, DefB, LastUse);
        for (unsigned X = std::max(DefB, 0); X < LastBlock; ++X)
          if (static_cast<int>(X) >= DefB && X < LastUse)
            ++Live[X][ClassOf(R)];
      }

  const unsigned RB = Config.Superblock.RegBudget;
  const unsigned Budget[2] = {RB ? RB : Config.Unroll.IntRegBudget,
                              RB ? RB : Config.Unroll.FPRegBudget};
  DenseMap<const MachineInstr *, unsigned> FinalBlock;
  for (const Node &N : Nodes) {
    if (!N.MI)
      continue;
    unsigned To = N.Home;
    if (!N.Pinned && N.Home > 0) {
      To = std::min(BlockAt(N.Cycle), N.Home);
      for (const MachineOperand &MO : N.MI->operands()) {
        if (!MO.isReg() || !MO.isUse() || !MO.getReg().isVirtual())
          continue;
        MachineInstr *Def = MRI->getVRegDef(MO.getReg());
        if (!Def)
          continue;
        auto FB = FinalBlock.find(Def);
        if (FB != FinalBlock.end())
          To = std::max(To, FB->second);
        else if (auto BI = BlockIdx.find(Def->getParent());
                 BI != BlockIdx.end())
          To = std::max(To, BI->second);
      }
      if (To < N.Home) {
        const unsigned C = ClassOf(N.MI->defs().begin()->getReg());
        unsigned Fit = To;
        for (unsigned X = N.Home; X-- > To;) {
          if (Live[X][C] + 1 > Budget[C]) {
            Fit = X + 1;
            break;
          }
        }
        if (Fit != To)
          ++NumPressureClamped;
        To = Fit;
        for (unsigned X = To; X < N.Home; ++X)
          ++Live[X][C];
      }
    }
    FinalBlock[N.MI] = To;
    if (To < N.Home)
      Moves.push_back({N.MI, N.Home, To});
  }

  if (Stats)
    Stats->Hoistable += Moves.size();
  return true;
}

void StarbugSuperblock::materialize(const Trace &T, ArrayRef<Move> Moves) {
  for (const Move &M : Moves) {
    MachineBasicBlock *To = T.Blocks[M.To];
    MachineInstr *MI = M.MI;
    To->splice(To->getFirstTerminator(), MI->getParent(), MI->getIterator());
    MI->clearKillInfo();
    for (const MachineOperand &MO : MI->operands())
      if (MO.isReg() && MO.isUse() && MO.getReg().isVirtual())
        MRI->clearKillFlags(MO.getReg());
    MI->setDebugLoc(
        DebugLoc::getMergedLocation(MI->getDebugLoc(), To->findBranchDebugLoc()));
    ++NumHoisted;
    NumExitsCrossed += M.From - M.To;
    LLVM_DEBUG(dbgs() << "starbug-superblock: " << printMBBReference(*To)
                      << " <- bb." << T.Blocks[M.From]->getNumber() << ": "
                      << *MI);
  }
}

static const char *stopName(StopReason R) {
  switch (R) {
  case StopReason::End:
    return "end";
  case StopReason::LowProbability:
    return "low-prob";
  case StopReason::Visited:
    return "visited";
  case StopReason::SideEntrance:
    return "side-entrance";
  case StopReason::BackEdge:
    return "back-edge";
  case StopReason::LoopBoundary:
    return "loop-boundary";
  case StopReason::IfConvertible:
    return "if-convertible";
  case StopReason::Unanalyzable:
    return "unanalyzable";
  case StopReason::MaxBlocks:
    return "max-blocks";
  }
  llvm_unreachable("unknown stop reason");
}

bool StarbugSuperblock::runOnMachineFunction(MachineFunction &MF) {
  if (skipFunction(MF.getFunction()))
    return false;
  const auto &ST = MF.getSubtarget<RISCVSubtarget>();
  if (!ST.hasStarbugVLIW())
    return false;
  Config = StarbugVLIWConfig::fromCommandLine();
  const SuperblockMode Mode = Config.Superblock.Mode;
  if (Mode == SuperblockMode::Off)
    return false;
  MRI = &MF.getRegInfo();
  if (!MRI->isSSA())
    return false;

  TII = ST.getInstrInfo();
  TRI = ST.getRegisterInfo();
  MBPI = &getAnalysis<MachineBranchProbabilityInfoWrapperPass>().getMBPI();
  MBFI = &getAnalysis<MachineBlockFrequencyInfoWrapperPass>().getMBFI();
  MLI = &getAnalysis<MachineLoopInfoWrapperPass>().getLI();
  SchedModel.init(&ST);

  FunctionStats Stats;
  const bool WantStats = Mode == SuperblockMode::Stats;

  bool Changed = false;
  if (Mode == SuperblockMode::On && Config.Superblock.TailDupBudget > 0)
    Changed |= removeSideEntrances(MF);

  SmallVector<Trace, 8> Traces;
  formTraces(MF, /*AllowSideEntrance=*/false, Traces,
             WantStats ? &Stats.Stops : nullptr);

  for (const Trace &T : Traces) {
    ++NumSuperblocks;
    SmallVector<Move, 16> Moves;
    if (!scheduleTrace(T, Moves, WantStats ? &Stats : nullptr))
      continue;
    if (Mode == SuperblockMode::On && !Moves.empty()) {
      materialize(T, Moves);
      Changed = true;
    }
  }

  if (!WantStats)
    return Changed;

  DenseSet<const MachineBasicBlock *> InTrace, BelowHead;
  for (const Trace &T : Traces) {
    ++Stats.Traces;
    Stats.TraceBlocks += T.Blocks.size();
    for (MachineBasicBlock *MBB : T.Blocks)
      InTrace.insert(MBB);
    BelowHead.insert(T.Blocks.begin() + 1, T.Blocks.end());
  }
  SmallVector<Trace, 8> TailDupTraces;
  formTraces(MF, /*AllowSideEntrance=*/true, TailDupTraces, nullptr);
  DenseSet<const MachineBasicBlock *> InTailDupTrace, BelowHeadTailDup;
  for (const Trace &T : TailDupTraces) {
    for (MachineBasicBlock *MBB : T.Blocks)
      InTailDupTrace.insert(MBB);
    BelowHeadTailDup.insert(T.Blocks.begin() + 1, T.Blocks.end());
  }

  for (const MachineBasicBlock &MBB : MF) {
    const unsigned N = countInstrs(MBB);
    const double W = MBFI->getBlockFreqRelativeToEntryBlock(&MBB) * N;
    ++Stats.Blocks;
    Stats.InstrCount += N;
    Stats.Weighted += W;
    if (InTrace.contains(&MBB))
      Stats.WeightedInTraces += W;
    if (InTailDupTrace.contains(&MBB))
      Stats.WeightedInTracesTailDup += W;
    if (BelowHead.contains(&MBB))
      Stats.WeightedBelowHead += W;
    if (BelowHeadTailDup.contains(&MBB))
      Stats.WeightedBelowHeadTailDup += W;
  }

  auto Share = [&](double Part) {
    return Stats.Weighted > 0.0 ? Part / Stats.Weighted : 0.0;
  };
  raw_ostream &OS = errs();
  OS << "starbug-superblock: " << MF.getName() << " blocks=" << Stats.Blocks
     << " avg-block="
     << format("%.2f", Stats.Blocks ? double(Stats.InstrCount) / Stats.Blocks
                                    : 0.0)
     << " traces=" << Stats.Traces << " trace-blocks=" << Stats.TraceBlocks
     << " too-large=" << Stats.TracesTooLarge
     << " coverage=" << format("%.3f", Share(Stats.WeightedInTraces))
     << " coverage-taildup="
     << format("%.3f", Share(Stats.WeightedInTracesTailDup))
     << " below-head=" << format("%.3f", Share(Stats.WeightedBelowHead))
     << " below-head-taildup="
     << format("%.3f", Share(Stats.WeightedBelowHeadTailDup))
     << " speculable=" << Stats.Speculable
     << " speculable-load=" << Stats.SpeculableLoad
     << " blocked-load=" << Stats.BlockedLoad
     << " blocked-store=" << Stats.BlockedStore
     << " blocked-div=" << Stats.BlockedDiv
     << " blocked-other=" << Stats.BlockedOther
     << " hoistable=" << Stats.Hoistable << " stops:";
  for (unsigned R = 0; R <= static_cast<unsigned>(StopReason::MaxBlocks); ++R)
    if (unsigned C = Stats.Stops.lookup(R))
      OS << ' ' << stopName(static_cast<StopReason>(R)) << '=' << C;
  OS << '\n';
  return false;
}
