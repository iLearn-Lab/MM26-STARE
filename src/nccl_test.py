# import os
# import torch
# import torch.distributed as dist
# import torch.nn as nn
# from torch.nn.parallel import DistributedDataParallel as DDP

# def main():
#     dist.init_process_group(backend="nccl", init_method="env://")
#     local_rank = int(os.environ["LOCAL_RANK"])
#     torch.cuda.set_device(local_rank)

#     m = nn.Linear(8, 8).cuda()
#     m = DDP(m, device_ids=[local_rank])

#     x = torch.randn(4, 8, device="cuda")
#     y = m(x).sum()
#     y.backward()

#     dist.barrier()
#     if dist.get_rank() == 0:
#         print("DDP smoke test OK")
#     dist.destroy_process_group()

# if __name__ == "__main__":
#     main()

# nccl_smoke_verbose.py
import os, time, datetime
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

def main():
    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        timeout=datetime.timedelta(seconds=90)
    )
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.cuda.set_device(local_rank)

    # 1) 显式做一次 all_reduce，能覆盖 90% 初始化/接口绑定问题
    x = torch.ones(1, device="cuda") * rank
    t0 = time.time()
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    ms = (time.time() - t0) * 1000
    assert int(x.item()) == sum(range(world)), f"all_reduce wrong: {x.item()} vs {sum(range(world))}"

    # 2) 再跑一次 DDP 反传，同步梯度
    m = nn.Linear(8, 8, bias=False).cuda()
    m = DDP(m, device_ids=[local_rank])
    y = m(torch.randn(4, 8, device="cuda")).sum()
    y.backward()

    dist.barrier()
    print(f"[Rank {rank}/{world}] all_reduce OK ({ms:.1f} ms), DDP backward OK.")
    if rank == 0:
        print("DDP smoke test OK")
    dist.destroy_process_group()

if __name__ == "__main__":
    main()