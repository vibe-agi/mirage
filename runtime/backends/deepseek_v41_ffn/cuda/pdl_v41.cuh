// Programmatic dependent launch (PDL, sm_90+) for the source-built V4.1
// decode kernels.
//
// A kernel launched with programmatic stream serialization
// (CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION /
// cudaLaunchAttributeProgrammaticStreamSerialization) may be scheduled
// before the previous kernel in its stream has completed, which removes the
// ~2 us kernel-boundary gap on GB10 (V3 probe, 2026-10-01). MIRAGE_V41_PDL_ENTRY
// must be the first statement of every such kernel:
//   * griddepcontrol.launch_dependents lets the NEXT kernel be scheduled
//     once every CTA of this grid has started;
//   * griddepcontrol.wait blocks until the PREVIOUS kernel has completed and
//     its memory operations are visible.
// So the kernel reads and writes nothing before its predecessor is done: the
// arithmetic and every byte are unchanged; only launch latency overlaps.
// Under an ordinary launch both instructions are no-ops. Kernels without this
// entry (admitted AOT cubins, cuBLAS, NCCL) must keep ordinary launches; edges
// other than kernel -> kernel in one stream (event waits, copies, memsets)
// stay fully serialized either way.
#pragma once

#define MIRAGE_V41_PDL_ENTRY() \
  asm volatile("griddepcontrol.launch_dependents;\n\tgriddepcontrol.wait;\n" ::: "memory")
