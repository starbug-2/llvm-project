; Superblock scheduling: operations that cannot fault move above a 5% side
; exit. Stores and divides never do. A load does only with
; -starbug-superblock-speculate-loads, and only when its address is in range
; independent of the exit. A side entrance ends the trace,
; a small triangle is left for if-conversion, and a move that would push
; more values across the exit than the register budget is not made.
;
; RUN: llc -mtriple=riscv32 -mcpu=starbug-vliw -mattr=+m,+f \
; RUN:   -starbug-superblock=on -stop-after=starbug-superblock-sched -o - %s \
; RUN:   | FileCheck %s --check-prefixes=MIR,NOIFC,BUDGET18
; RUN: llc -mtriple=riscv32 -mcpu=starbug-vliw -mattr=+m,+f \
; RUN:   -starbug-superblock=on -debugify-and-strip-all-safe \
; RUN:   -stop-after=starbug-superblock-sched -o - %s \
; RUN:   | FileCheck %s --check-prefixes=MIR,NOIFC,BUDGET18
; RUN: llc -mtriple=riscv32 -mcpu=starbug-vliw -mattr=+m,+f \
; RUN:   -starbug-superblock=on -starbug-superblock-reg-budget=32 \
; RUN:   -starbug-superblock-include-ifconvertible \
; RUN:   -stop-after=starbug-superblock-sched -o - %s \
; RUN:   | FileCheck %s --check-prefixes=MIR,IFC,BUDGET32
; RUN: llc -mtriple=riscv32 -mcpu=starbug-vliw -mattr=+m,+f \
; RUN:   -starbug-superblock=on -starbug-superblock-taildup-budget=16 \
; RUN:   -stop-after=starbug-superblock-sched -verify-machineinstrs -o - %s \
; RUN:   | FileCheck %s --check-prefix=TD
; RUN: llc -mtriple=riscv32 -mcpu=starbug-vliw -mattr=+m,+f \
; RUN:   -starbug-superblock=on -starbug-superblock-taildup-budget=2 \
; RUN:   -stop-after=starbug-superblock-sched -o - %s \
; RUN:   | FileCheck %s --check-prefix=TDSMALL
; RUN: llc -mtriple=riscv32 -mcpu=starbug-vliw -mattr=+m,+f \
; RUN:   -starbug-superblock=off -stop-after=starbug-superblock-sched -o - %s \
; RUN:   | FileCheck %s --check-prefix=OFF
; RUN: llc -mtriple=riscv32 -mcpu=starbug-vliw -mattr=+m,+f \
; RUN:   -starbug-superblock=stats -o /dev/null %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=STATS
; RUN: llc -mtriple=riscv32 -mcpu=starbug-vliw -mattr=+m,+f \
; RUN:   -starbug-superblock=on -starbug-superblock-speculate-loads \
; RUN:   -stop-after=starbug-superblock-sched -verify-machineinstrs -o - %s \
; RUN:   | FileCheck %s --check-prefix=SPECLD
; RUN: llc -mtriple=riscv32 -mcpu=starbug-vliw -mattr=+m,+f \
; RUN:   -starbug-superblock=stats -starbug-superblock-speculate-loads \
; RUN:   -o /dev/null %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=SPECLD-STATS
; RUN: llc -mtriple=riscv32 -mcpu=starbug-vliw -mattr=+m,+f \
; RUN:   -starbug-superblock=on -o - %s | FileCheck %s --check-prefix=ASM

target triple = "riscv32"

; STATS: starbug-superblock: hoist_alu {{.*}} traces=1 trace-blocks=2 {{.*}} speculable=3 speculable-load=0 blocked-load=1 blocked-store=0 blocked-div=1 blocked-other=1 hoistable=2
; STATS: starbug-superblock: no_hoist_unsafe {{.*}} blocked-load=1 blocked-store=1 blocked-div=2 {{.*}} hoistable=0
; STATS: starbug-superblock: side_entrance {{.*}} traces=0 {{.*}} side-entrance=1
; STATS: starbug-superblock: pressure {{.*}} traces=1 {{.*}} hoistable=0
; STATS: starbug-superblock: triangle {{.*}} traces=0 {{.*}} if-convertible=1

; The side exit to %rare is 5% likely. mul and add do not fault, so they
; move above it and share the branch's packet. The second load and the
; divide stay below it.
;
; MIR-LABEL: name: hoist_alu
; MIR:       bb.0.entry:
; MIR:         LW
; MIR-NEXT:    MUL
; MIR-NEXT:    ADD
; MIR-NEXT:    BEQ
; MIR:       bb.1.body:
; MIR-NEXT:    LW
; MIR-NEXT:    DIV
;
; OFF-LABEL: name: hoist_alu
; OFF:       bb.0.entry:
; OFF-NOT:     MUL
; OFF:       bb.1.body:
; OFF-NEXT:    MUL
;
; ASM-LABEL: hoist_alu:
; ASM:         lw
; ASM-NEXT:    mul
; ASM:       # %bb.1:
define i32 @hoist_alu(i32 %a, i32 %b, i32 %c, ptr %p) nounwind {
entry:
  %x = load i32, ptr %p, align 4
  %cmp = icmp eq i32 %x, 0
  br i1 %cmp, label %rare, label %body, !prof !0
body:
  %m = mul i32 %a, %b
  %s = add i32 %m, %c
  %q = getelementptr i32, ptr %p, i32 1
  %y = load i32, ptr %q, align 4
  %d = sdiv i32 %s, %y
  %r = add i32 %d, %s
  ret i32 %r
rare:
  ret i32 %a
}

; Nothing here may cross the exit: a load, a store, an integer divide and an
; FP divide. Their operands are all ready above the branch.
;
; MIR-LABEL: name: no_hoist_unsafe
; MIR:       bb.0.entry:
; MIR-NOT:     {{LW|SW|DIVU|FDIV_S}}
; MIR:         BEQ
; MIR:       bb.1.body:
; MIR-NEXT:    LW
; MIR-NEXT:    SW
; MIR-NEXT:    DIVU
; MIR-NEXT:    FDIV_S
define float @no_hoist_unsafe(i32 %a, i32 %b, float %f, float %g, ptr %p,
                              ptr %o) nounwind {
entry:
  %cmp = icmp eq i32 %a, 0
  br i1 %cmp, label %rare, label %body, !prof !0
body:
  %v = load i32, ptr %p, align 4
  store i32 %b, ptr %o, align 4
  %d = udiv i32 %a, %b
  %fd = fdiv float %f, %g
  %vf = sitofp i32 %v to float
  %df = sitofp i32 %d to float
  %s0 = fadd float %fd, %vf
  %s1 = fadd float %s0, %df
  ret float %s1
rare:
  ret float %f
}

; %body is also reached from %mid, so entry and %body are not one superblock.
;
; MIR-LABEL: name: side_entrance
; MIR:       bb.0.entry:
; MIR-NOT:     MUL
; MIR:       bb.2.body:
; MIR-NEXT:    PHI
; MIR-NEXT:    MUL
;
; With a tail-duplication budget, the hot edge gets its own copy of %body,
; so entry -> copy is a superblock and the mul moves above the exit. The
; original %body now has only %mid as a predecessor, and its own mul moves
; into %mid.
;
; TD-LABEL: name: side_entrance
; TD:       bb.0.entry:
; TD:         MUL
; TD:         BEQ
; TD:       bb.3:
; TD-NOT:     MUL
; TD:         ADD
; TD:         PseudoRET
; TD:       bb.1.mid:
; TD:         ADDI
; TD-NEXT:    MUL
; TD:       bb.2.body:
; TD-NEXT:    PHI
; TD-NEXT:    ADD
;
; The four instructions of %body do not fit a budget of two, so nothing is
; copied.
;
; TDSMALL-LABEL: name: side_entrance
; TDSMALL:       bb.0.entry:
; TDSMALL-NOT:     MUL
; TDSMALL:       bb.2.body:
; TDSMALL-NEXT:    PHI
; TDSMALL-NEXT:    MUL
define i32 @side_entrance(i32 %a, i32 %b, i32 %c) nounwind {
entry:
  %cmp = icmp eq i32 %a, 0
  br i1 %cmp, label %mid, label %body, !prof !0
mid:
  %t = add i32 %a, 7
  br label %body
body:
  %p = phi i32 [ %t, %mid ], [ %b, %entry ]
  %m = mul i32 %b, %c
  %r = add i32 %m, %p
  ret i32 %r
}

; Twenty loaded values are live across the exit, more than the 18-register
; budget, so the mul stays below the branch. With a budget of 32 it moves.
;
; MIR-LABEL:     name: pressure
; BUDGET18:      BEQ
; BUDGET18:      bb.1.body:
; BUDGET18-NEXT:   MUL
; BUDGET32:        MUL
; BUDGET32:        BEQ
; BUDGET32:      bb.1.body:
; BUDGET32-NOT:    MUL
; BUDGET32:        PseudoRET
@arr = global [20 x i32] zeroinitializer, align 4

define i32 @pressure(i32 %a, i32 %b, i32 %k) nounwind {
entry:
  %p0 = getelementptr i32, ptr @arr, i32 0
  %p1 = getelementptr i32, ptr @arr, i32 1
  %p2 = getelementptr i32, ptr @arr, i32 2
  %p3 = getelementptr i32, ptr @arr, i32 3
  %p4 = getelementptr i32, ptr @arr, i32 4
  %p5 = getelementptr i32, ptr @arr, i32 5
  %p6 = getelementptr i32, ptr @arr, i32 6
  %p7 = getelementptr i32, ptr @arr, i32 7
  %p8 = getelementptr i32, ptr @arr, i32 8
  %p9 = getelementptr i32, ptr @arr, i32 9
  %p10 = getelementptr i32, ptr @arr, i32 10
  %p11 = getelementptr i32, ptr @arr, i32 11
  %p12 = getelementptr i32, ptr @arr, i32 12
  %p13 = getelementptr i32, ptr @arr, i32 13
  %p14 = getelementptr i32, ptr @arr, i32 14
  %p15 = getelementptr i32, ptr @arr, i32 15
  %p16 = getelementptr i32, ptr @arr, i32 16
  %p17 = getelementptr i32, ptr @arr, i32 17
  %p18 = getelementptr i32, ptr @arr, i32 18
  %p19 = getelementptr i32, ptr @arr, i32 19
  %v0 = load volatile i32, ptr %p0, align 4
  %v1 = load volatile i32, ptr %p1, align 4
  %v2 = load volatile i32, ptr %p2, align 4
  %v3 = load volatile i32, ptr %p3, align 4
  %v4 = load volatile i32, ptr %p4, align 4
  %v5 = load volatile i32, ptr %p5, align 4
  %v6 = load volatile i32, ptr %p6, align 4
  %v7 = load volatile i32, ptr %p7, align 4
  %v8 = load volatile i32, ptr %p8, align 4
  %v9 = load volatile i32, ptr %p9, align 4
  %v10 = load volatile i32, ptr %p10, align 4
  %v11 = load volatile i32, ptr %p11, align 4
  %v12 = load volatile i32, ptr %p12, align 4
  %v13 = load volatile i32, ptr %p13, align 4
  %v14 = load volatile i32, ptr %p14, align 4
  %v15 = load volatile i32, ptr %p15, align 4
  %v16 = load volatile i32, ptr %p16, align 4
  %v17 = load volatile i32, ptr %p17, align 4
  %v18 = load volatile i32, ptr %p18, align 4
  %v19 = load volatile i32, ptr %p19, align 4
  %cmp = icmp eq i32 %k, 0
  br i1 %cmp, label %rare, label %body, !prof !0
body:
  %m = mul i32 %a, %b
  %s0 = add i32 %v0, %v1
  %s1 = add i32 %s0, %v2
  %s2 = add i32 %s1, %v3
  %s3 = add i32 %s2, %v4
  %s4 = add i32 %s3, %v5
  %s5 = add i32 %s4, %v6
  %s6 = add i32 %s5, %v7
  %s7 = add i32 %s6, %v8
  %s8 = add i32 %s7, %v9
  %s9 = add i32 %s8, %v10
  %s10 = add i32 %s9, %v11
  %s11 = add i32 %s10, %v12
  %s12 = add i32 %s11, %v13
  %s13 = add i32 %s12, %v14
  %s14 = add i32 %s13, %v15
  %s15 = add i32 %s14, %v16
  %s16 = add i32 %s15, %v17
  %s17 = add i32 %s16, %v18
  %s18 = add i32 %s17, %v19
  %r = add i32 %s18, %m
  ret i32 %r
rare:
  ret i32 %a
}

; The likely path runs through a small conditional body that rejoins at
; %join: the packetizer's if-conversion owns that shape. When the shape is
; included, the mul moves; the add needs the mul's result two cycles later
; and stays.
;
; MIR-LABEL:  name: triangle
; NOIFC:      bb.0.entry:
; NOIFC-NOT:    MUL
; NOIFC:      bb.1.then:
; NOIFC:        MUL
; IFC:          MUL
; IFC-NEXT:     BEQ
; IFC:        bb.1.then:
; IFC-NOT:      MUL
; IFC:          ADD
define i32 @triangle(i32 %a, i32 %b, i32 %c) nounwind {
entry:
  %cmp = icmp eq i32 %a, 0
  br i1 %cmp, label %join, label %then, !prof !0
then:
  %m = mul i32 %b, %c
  %t = add i32 %m, %a
  br label %join
join:
  %p = phi i32 [ %t, %then ], [ %b, %entry ]
  ret i32 %p
}

; A volatile asm (here a cycle-counter read) is a barrier. The mul before it
; moves above the exit; the xor after it stays below the asm, or it would
; leave the timed region.
;
; MIR-LABEL: name: barrier
; MIR:       bb.0.entry:
; MIR:         MUL
; MIR-NOT:     XOR
; MIR:         BEQ
; MIR:       bb.1.body:
; MIR:         INLINEASM
; MIR-NEXT:    XOR
define i32 @barrier(i32 %a, i32 %b, i32 %c) nounwind {
entry:
  %cmp = icmp eq i32 %a, 0
  br i1 %cmp, label %rare, label %body, !prof !0
body:
  %m = mul i32 %b, %c
  %t = call i32 asm sideeffect "rdcycle $0", "=r"()
  %x = xor i32 %b, %c
  %s = add i32 %m, %x
  %r = add i32 %s, %t
  ret i32 %r
rare:
  ret i32 %a
}

; A constant-offset load from a sized global, an alloca, or a dereferenceable
; argument is in range on every path, so it moves above the 5% exit. The
; argument also carries an alignment: a word load of an unaligned pointer can
; still trap. A bare pointer, a volatile global load, and a variable index
; stay below the exit.
;
; SPECLD-LABEL: name: hoist_global
; SPECLD:       bb.0.entry:
; SPECLD:         LW
; SPECLD:         BEQ
; SPECLD:       bb.1.body:
; SPECLD-NOT:     LW
;
; SPECLD-STATS: starbug-superblock: hoist_global {{.*}} speculable-load=1 blocked-load=0 {{.*}} hoistable=2
; STATS: starbug-superblock: hoist_global {{.*}} speculable-load=0 blocked-load=1
@sg = internal global [2 x i32] zeroinitializer, align 4

define i32 @hoist_global(i32 %k) nounwind {
entry:
  %cmp = icmp eq i32 %k, 0
  br i1 %cmp, label %rare, label %body, !prof !0
body:
  %p = getelementptr i32, ptr @sg, i32 1
  %v = load i32, ptr %p, align 4
  ret i32 %v
rare:
  ret i32 0
}

; SPECLD-LABEL: name: hoist_alloca
; SPECLD:       bb.0.entry:
; SPECLD:         LW
; SPECLD:         BEQ
; SPECLD:       bb.1.body:
; SPECLD-NOT:     LW
;
; SPECLD-STATS: starbug-superblock: hoist_alloca {{.*}} speculable-load=1 blocked-load=0 {{.*}} hoistable=1
; STATS: starbug-superblock: hoist_alloca {{.*}} speculable-load=0 blocked-load=1
define i32 @hoist_alloca(i32 %k) nounwind {
entry:
  %a = alloca [2 x i32], align 4
  %cmp = icmp eq i32 %k, 0
  br i1 %cmp, label %rare, label %body, !prof !0
body:
  %p = getelementptr i32, ptr %a, i32 1
  %v = load i32, ptr %p, align 4
  ret i32 %v
rare:
  ret i32 0
}

; SPECLD-LABEL: name: hoist_deref_arg
; SPECLD:       bb.0.entry:
; SPECLD:         LW
; SPECLD:         BEQ
; SPECLD:       bb.1.body:
; SPECLD-NOT:     LW
;
; SPECLD-STATS: starbug-superblock: hoist_deref_arg {{.*}} speculable-load=1 blocked-load=0 {{.*}} hoistable=1
; STATS: starbug-superblock: hoist_deref_arg {{.*}} speculable-load=0 blocked-load=1
define i32 @hoist_deref_arg(ptr align 4 dereferenceable(8) %p, i32 %k) nounwind {
entry:
  %cmp = icmp eq i32 %k, 0
  br i1 %cmp, label %rare, label %body, !prof !0
body:
  %q = getelementptr i32, ptr %p, i32 1
  %v = load i32, ptr %q, align 4
  ret i32 %v
rare:
  ret i32 0
}

; SPECLD-LABEL: name: no_hoist_bare
; SPECLD:       bb.0.entry:
; SPECLD-NOT:     LW
; SPECLD:         BEQ
; SPECLD:       bb.1.body:
; SPECLD:         LW
;
; SPECLD-STATS: starbug-superblock: no_hoist_bare {{.*}} speculable-load=0 blocked-load=1
; STATS: starbug-superblock: no_hoist_bare {{.*}} speculable-load=0 blocked-load=1
define i32 @no_hoist_bare(ptr %p, i32 %k) nounwind {
entry:
  %cmp = icmp eq i32 %k, 0
  br i1 %cmp, label %rare, label %body, !prof !0
body:
  %v = load i32, ptr %p, align 4
  ret i32 %v
rare:
  ret i32 0
}

; SPECLD-LABEL: name: no_hoist_volatile
; SPECLD:       bb.0.entry:
; SPECLD-NOT:     LW
; SPECLD:         BEQ
; SPECLD:       bb.1.body:
; SPECLD:         LW
;
; SPECLD-STATS: starbug-superblock: no_hoist_volatile {{.*}} speculable-load=0 blocked-load=1
; STATS: starbug-superblock: no_hoist_volatile {{.*}} speculable-load=0 blocked-load=1
@sv = internal global i32 0, align 4

define i32 @no_hoist_volatile(i32 %k) nounwind {
entry:
  %cmp = icmp eq i32 %k, 0
  br i1 %cmp, label %rare, label %body, !prof !0
body:
  %v = load volatile i32, ptr @sv, align 4
  ret i32 %v
rare:
  ret i32 0
}

; SPECLD-LABEL: name: no_hoist_varidx
; SPECLD:       bb.0.entry:
; SPECLD-NOT:     LW
; SPECLD:         BEQ
; SPECLD:       bb.1.body:
; SPECLD:         LW
;
; SPECLD-STATS: starbug-superblock: no_hoist_varidx {{.*}} speculable-load=0 blocked-load=1
; STATS: starbug-superblock: no_hoist_varidx {{.*}} speculable-load=0 blocked-load=1
@svx = internal global [8 x i32] zeroinitializer, align 4

define i32 @no_hoist_varidx(i32 %i, i32 %k) nounwind {
entry:
  %cmp = icmp eq i32 %k, 0
  br i1 %cmp, label %rare, label %body, !prof !0
body:
  %p = getelementptr i32, ptr @svx, i32 %i
  %v = load i32, ptr %p, align 4
  ret i32 %v
rare:
  ret i32 0
}

!0 = !{!"branch_weights", i32 5, i32 95}
