// Position-independent fragments copied into translated blocks. They refer
// only to registers, the LeanFrame ABI in translated.rs, and local labels.
.pushsection .rodata.lambda_vm_aot,"a",@progbits
.macro fragment name
    .pushsection .data.rel.ro.lambda_vm_aot,"aw",@progbits
    .balign 8
    .globl lambda_vm_aot_\name
    .hidden lambda_vm_aot_\name
    .type lambda_vm_aot_\name,@object
lambda_vm_aot_\name:
    .quad .Lstart_\name
    .quad .Lend_\name - .Lstart_\name
    .size lambda_vm_aot_\name, . - lambda_vm_aot_\name
    .popsection
.Lstart_\name:
.endm
.macro finish name
.Lend_\name:
.endm

fragment block_clock
    mov r10d, edx
    shl r10d, 2
    mov r11d, [r9 + 24]          // timestamp of the caller's end cycle
    sub r11d, r10d               // timestamp after this block
finish block_clock

fragment shadow_page
    mov r10, rax
    shr r10, 16
    mov rcx, [r9 + 160]          // table of registered shadow pages
    mov r10, [rcx + r10*8]
    test r10, r10                // a zero entry leaves to the keeper
finish shadow_page

fragment shadow_cell
    movzx ecx, ax
    shr ecx, 3
    lea r10, [r10 + rcx*4]       // one u32 timestamp per guest word
finish shadow_cell

fragment check_next_word
    mov rcx, [r9 + 168]          // second-word append cursor
    cmp rcx, [r9 + 176]          // one past its reserved capacity
finish check_next_word

fragment capture_next_word
    movq xmm2, rax
    and rax, -8
    movq xmm1, [rsi + rax + 8]
    movq [rcx], xmm1             // second word's old value
    movq rax, xmm2
    movd xmm1, [r10 + 4]
    movd [rcx + 8], xmm1         // second word's old timestamp
    add rcx, 16
    mov [r9 + 168], rcx
finish capture_next_word

fragment stamp_next_word
    mov [r10 + 4], ecx
    movd xmm1, [r9 + 184]        // index to put in WordAccess.next
    inc dword ptr [r9 + 184]
finish stamp_next_word

fragment capture_first_word
    mov [r10], ecx               // new timestamp, old is in xmm0
    lea rcx, [rax - 0x10000000]  // undo the high-region offset
    mov [r12], rcx               // guest address
    mov rcx, rax
    and rcx, -8
    mov rcx, [rsi + rcx]
    mov [r12 + 8], rcx           // first word's old value
    movd [r12 + 16], xmm0        // first word's old timestamp
    mov r10, r12                 // remaining field is set by the caller
finish capture_first_word

fragment indirect_entry
    jae 1f                       // index outside entry table
    mov r10, [rcx + r10*8]
    test r10, r10
    je 1f                        // target inside a basic block
    jmp r10
1:  ret                          // return guest PC in rax
finish indirect_entry

fragment lean_entry
    push r12
    mov r12, [r9 + 8]
    call rcx
    mov [r9 + 8], r12
    pop r12
    ret
finish lean_entry

.purgem fragment
.purgem finish
.popsection
