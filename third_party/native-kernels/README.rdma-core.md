# Native RDMA dependency record

Mirage links installed `librdmacm` / `libibverbs` and the mlx5 provider. It does
not vendor their implementation, rsockets, Python bindings or a network framework.
The experimental wrapper is original Mirage C++, not copied upstream source.

- Upstream: <https://github.com/linux-rdma/rdma-core>
- Inspected tag: `v50.0`, annotated tag `70beef7ddbed193d29e13bbfd9c721bcc8c7e690`;
  source commit `bc6b4bc134532e952fe7f8efc251e1f89b912098`.
- Actual installed librdmacm/libibverbs: Ubuntu `50.0-2ubuntu0.2`; distribution
  patches mean the upstream tag alone is not a byte identity for these binaries.
- Local library/header byte identities and the independently compiled probe:
  `reports/qwen3-dual-node-demand-control/native-rdma/provenance.txt`.
- [Complete installed copyright and license notices](NOTICE.rdma-core.debian.txt)
  are retained, including per-file exceptions. librdmacm/libibverbs offer the
  OpenIB BSD option alongside GPL-2; Mirage uses the BSD option where offered.
  No upstream source changes were made.
- The model container already contains libibverbs/mlx5; its missing librdmacm
  is supplied as the unmodified host `librdmacm.so.1` in the experiment's private
  library directory. No system library, CUDA backend or global preload is replaced.

Reviewed lifecycle sources: [CM implementation](https://github.com/linux-rdma/rdma-core/blob/bc6b4bc134532e952fe7f8efc251e1f89b912098/librdmacm/cma.c),
[mlx5 verbs](https://github.com/linux-rdma/rdma-core/blob/bc6b4bc134532e952fe7f8efc251e1f89b912098/providers/mlx5/verbs.c),
and [Linux UCMA cleanup](https://github.com/torvalds/linux/blob/v6.8/drivers/infiniband/core/ucma.c).
Linux v6.8 is a source reference, not a claim that the experimental host runs that exact kernel.
