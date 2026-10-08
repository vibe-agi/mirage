# Pinned container syscall policy

`moby-default.json` is unchanged from the official
[Moby profiles repository](https://github.com/moby/profiles/blob/6fe7deb1b9fb7c0397a4593480d7d22b9ee8caef/seccomp/default.json),
revision `6fe7deb1b9fb7c0397a4593480d7d22b9ee8caef`.
Its 17,867 file bytes have SHA-256
`6416b47770785a41ac59073cdc77d9fe98517df2799dc83ef207e622de3053f6`.
The upstream Apache-2.0 license is retained as `LICENSE`.

`deploy._seccomp_bytes` checks the base bytes, then appends one unconditional
`SCMP_ACT_ALLOW` rule containing only `io_uring_setup`, `io_uring_enter`, and
`io_uring_register`. All upstream architecture, argument, capability and errno
rules remain unchanged. The derived compact JSON plus newline is installed
under the protected host state root and pinned in immutable generation config.
The Docker CLI receives `seccomp=<absolute-policy-file>` and the ownership gate
expects the actual compact JSON content in `HostConfig.SecurityOpt` (the
[official Docker CLI parser](https://github.com/docker/cli/blob/v28.5.1/cli/command/container/opts.go)
reads and compacts the supplied file).

This policy retains the default deny action and the container's nonroot user,
read-only root filesystem, dropped capabilities and no-new-privileges setting.
It does not change any daemon or host policy. Actual compatibility is established
by the bounded `guard.py io-probe` under the selected image/runtime/security
settings. Every production entry repeats that prerequisite before native exec;
a policy declaration alone is not execution evidence.
