; REQUIRES: asserts
;
; WindowScheduler refuses a counted loop because the induction update is
; marked shouldIgnoreForPipelining, which that scheduler treats as unsupported.
; -window-sched=force therefore leaves the loop unpipelined.
;
; The register-pressure search is on for this CPU. A margin of 99 rejects
; every schedule that uses more than one percent of a register class.
;
; RUN: llc -mtriple=riscv32 -mcpu=starbug-vliw -O3 -window-sched=force -debug-only=pipeliner < %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=WINDOW
; RUN: llc -mtriple=riscv32 -mcpu=starbug-vliw -O3 -pipeliner-mve-cg=false -pipeliner-register-pressure-margin=99 -debug-only=pipeliner < %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PRESSURE

; WINDOW: not allowed in window scheduling
; PRESSURE: too high register pressure

define void @two_loads(ptr noalias %a, ptr noalias %b, ptr noalias %out, i32 %n) {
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
