; Software pipelining for starbug-vliw.
;
; The kernel is emitted in modulo-cycle order. A STARBUG_CYCLE_FENCE between
; two cycles stops the post-RA scheduler and the packetizer from pulling the
; next cycle into the current packet. The packetizer deletes the fence.
;
; Modulo variable expansion is on for this CPU. -pipeliner-mve-cg=false selects
; the ordinary expander, which is the schedule the fence check is written
; against. -verify-machineinstrs covers the default expander.
;
; RUN: llc -mtriple=riscv32 -mcpu=starbug-vliw -O3 -pipeliner-mve-cg=false -stop-before=starbug-vliw-packetizer < %s | FileCheck %s --check-prefix=FENCE
; RUN: llc -mtriple=riscv32 -mcpu=starbug-vliw -O3 -pipeliner-mve-cg=false < %s | FileCheck %s --check-prefix=ASM
; RUN: llc -mtriple=riscv32 -mcpu=starbug-vliw -O3 -verify-machineinstrs < %s -o /dev/null

define void @two_loads(ptr noalias %a, ptr noalias %b, ptr noalias %out, i32 %n) {
; FENCE-LABEL: name: two_loads
; The store is the cycle after the loads. The fence is the boundary.
; FENCE: LW
; FENCE: STARBUG_CYCLE_FENCE
; FENCE-NEXT: SW
; FENCE-NEXT: BNE
;
; ASM-LABEL: two_loads:
; ASM-NOT: STARBUG_CYCLE_FENCE
; The two issue cycles of the kernel are different packets, and the store
; stays in the later one, with the latch branch.
; ASM: sb2.header un, 0, 240
; ASM: lw
; ASM: sb2.header un, 0, 224
; ASM: lw
; ASM: sb2.header un, 0, 192
; ASM-NEXT: bne
; ASM-NEXT: sw
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit

loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %ap = getelementptr inbounds i32, ptr %a, i32 %i
  %bp = getelementptr inbounds i32, ptr %b, i32 %i
  %op = getelementptr inbounds i32, ptr %out, i32 %i
  %va = load i32, ptr %ap, align 4
  %vb = load i32, ptr %bp, align 4
  %s = add i32 %va, %vb
  store i32 %s, ptr %op, align 4
  %inc = add nuw i32 %i, 1
  %c = icmp slt i32 %inc, %n
  br i1 %c, label %loop, label %exit

exit:
  ret void
}
