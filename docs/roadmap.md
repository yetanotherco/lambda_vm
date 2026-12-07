# Roadmap for the virtual machine

This is a tentative list of features. It may change according to the project's needs. The [public roadmap](https://yetanotherco.github.io/lambda_vm_roadmap/) has the current plan.

## Basic building blocks

| Feature                     | Description                        | Status       |
|---------------------------- |------------------------------------|--------------|
| Documentation               | Explain how everything works       | In progress  |
| Field                       | Basic field type                   | First version|
| Poseidon hash               | Implement Poseidon-2 hash          | Planned      |
| Keccak                      | Implement Keccak hash function     | Done         |
| CPU FFT                     | Radix-2 Fast-Fourier transform in CPU | First version |
| Basic Merkle commitment     | Merkle tree                        | First version |
| Basic FRI                   | FRI proximity test                 | First version |
| Basic constraints           | Simple API for defining constraints for AIR | First version |
| Basic AIR                   | Algebraic intermediate representation for computations | First version |       

## Executor

| Feature                     | Description                        | Status       |
|---------------------------- |------------------------------------|--------------|
| Documentation               | Explain how the executor works     | In progress  |
| Minimal CPU                 | Minimal CPU that can perform basic operations | Done |
| RISCV64 CPU                 | Minimal version of the CPU with 52 RISCV instructions | Done |
| RISCV64IM CPU               | Working executor for RV64 virtual machine | Done |
| CPU with coprocessors       | Add coprocessors for special cryptographic operations   | Done |


## Trace generator

| Feature                     | Description                       | Status       |
|---------------------------- |-----------------------------------|--------------|
| Documentation               | Document trace generation and constraints | In progress |
| CPU                         | Implement CPU table with constraints | Done |
| ALU                         | Implement ALU tables with constraints| Done |
| Memory                      | Implement memory table with constraints | Done |
| Syscalls                    | Tables for coprocessors | Done |


## Proof system

| Feature                     | Description                       | Status       |
|---------------------------- |-----------------------------------|--------------|
| Documentation               | Prepare comprehensive documentation on proof system | In progress   |
| Lookup arguments            | Linking tables via lookup arguments | Done |
| Multi-table Merkle trees (MTMT)   | Merkle tree that can be used to commit to polynomials of various sizes | In progress
| Multi-FRI                   | Perform FRI using MTMT | Planned |
| 128-bit security target     | [Production proof security](cryptography/security.md) | Implemented |

## GPU and performance

| Feature                     | Description                       | Status       |
|---------------------------- |-----------------------------------|--------------|
| Fields                      | Improve field performance using assembly | Planned |
| GPU-Fast-Fourier transform      | Implement GPU version of FFT | Done |
| GPU-Merkle tree                 | Implement GPU version for Merkle trees | Done |
| Parallel trace generation   | Use GPU for fast trace generation | Planned |
| GPU-FRI | Perform FRI on GPU | Done |
  