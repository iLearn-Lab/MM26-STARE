# # 基本调试
# export NCCL_DEBUG=INFO
# export NCCL_ASYNC_ERROR_HANDLING=1

# # 选择网卡（很关键）：把 eno1/eth0/ib0 改成你机器的实际网卡名
# export NCCL_SOCKET_IFNAME=eno1
# # 若在没有 IB/RDMA 的环境，禁用 IB
# export NCCL_IB_DISABLE=1

# # 某些虚拟化/不稳定 P2P 场景
# # export NCCL_P2P_DISABLE=1

# # 看是否是阻塞等待更易暴露错误位置
# # export NCCL_BLOCKING_WAIT=1

# export CUDA_VISIBLE_DEVICES=0,1,2,3

# torchrun --standalone --nproc_per_node=4 nccl_test.py

# 1) 自动探测真实外网网卡名（不要用 lo）
IFACE=$(ip route get 1.1.1.1 | awk '{print $5; exit}')
echo "Using IFACE=$IFACE"

# 2) 设置调试 & 保守开关
# export NCCL_DEBUG=INFO
# export NCCL_ASYNC_ERROR_HANDLING=1
# export NCCL_SOCKET_IFNAME=$IFACE
# export GLOO_SOCKET_IFNAME=$IFACE
# export NCCL_IB_DISABLE=1         # 单机先禁 RDMA/IB
# export NCCL_SHM_DISABLE=1        # 先绕开 /dev/shm
# export NCCL_P2P_DISABLE=1        # 先绕开 NVLink/PCIe P2P

export NCCL_SOCKET_IFNAME=eno2
export GLOO_SOCKET_IFNAME=eno2
export NCCL_IB_DISABLE=1
unset NCCL_SHM_DISABLE
export NCCL_P2P_DISABLE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# 仅当你想尝试更快时再试：
export NCCL_P2P_DISABLE=0
export NCCL_P2P_LEVEL=PIX        # 只允许同桥/同NUMA内的 P2P

# unset NCCL_SHM_DISABLE
# unset NCCL_P2P_DISABLE
# 3) 运行
torchrun --standalone --nproc_per_node=4 nccl_test.py