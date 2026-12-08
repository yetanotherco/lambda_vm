# The virtual machine

A guest runs RISC-V instructions and can call the executor through `ECALL`. The number in register `a7` selects the call. For example, call 64 appends a guest buffer to public output and returns its byte count in `a0`. [Executor dispatch](../../executor/src/vm/instruction/execution.rs#L679)

The CPU dispatches loads and stores according to the aligned eight-byte RAM words they touch. Register accesses use a separate bus. The witness records these operations so the prover can link them to the instructions that issued them. [Word memory](../../prover/src/tables/word_cpu.rs#L1) · [CPU register interactions](../../prover/src/tables/cpu.rs#L969)

Follow an execution through the [VM flow](../general_flow.md).
