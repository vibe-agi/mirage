# Resident 启动读取的文件缓存管理

2026-09-13。上一Goal轮为实质progress：GLM双机新文本版本、记录容量修复、134forward已执行；
此切片继续解决实际资源压力，不改变“多机GLM正常工作”目标或将短测试当完成。

## 已测依据与固定seam

Head采样`file - shmem`约12.4GB，Resident目标映像/shmem约21.97GB，不能将两者重复相加。
只改变ModelPackageLoader在Runtime Activation期间读取真实Resident pack的内部策略：
每次成功pread后，对已消费完整页给出DONTNEED建议；不对metadata、GPU映像或全机cache操作。
8MiB读上限、整image/view SHA、FD身份验证、v1接口与数学均保留。
Linux建议返回非零时明确失败并释放部分激活资源；其它平台保留原读取行为。
返回零并不保证内核实际回收页，部分页/脏页有保留条件，性能另用真机数据判定。
来源：[Linux man-pages](https://man7.org/linux/man-pages/man2/posix_fadvise.2.html)。

Main独占loader/CMake/集成/GPU；Agent A仅测试`test_model_package_native.py`与
`tests/model_package_native_harness.cpp`。测试沿真实Package/Binding→Loader→ModelSession，
仅测试ELF包裹外部pread/posix_fadvise；不新增公共FS接口或在线test hook。

## 顺序与验收

- [x] 首个16MiB+68B fixture真实RED→GREEN：按已读整页流式建议、metadata隔离、数据/reset/退役。
- [x] EINTR/短读/EOF/EIO/advice错误，SHA/身份负例，run/reset无新增I/O/advice。
- [x] 独立Linux Release/ASan/UBSan及链接符号确认，Main完整diff Review。
- [x] 同一GLM Package与原1848/2416槽，fresh新ELF两机完整38×566数值及22800 Lease核对。
- [x] 同槽位真实cgroup file/shmem/inactive_file/peak/events；16与64输出/reset均通过，峰值约87.12/86.63GiB。
- [ ] 若门通过，再继续多文本/串行请求/取消、上下文能力与工程数据面；Goal不提前完成。

不重建730GB权重，不扩建通用I/O框架、不使用全局drop_caches、不commit/push。
