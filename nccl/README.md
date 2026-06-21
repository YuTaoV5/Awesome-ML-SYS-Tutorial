# 四层学习路径: NCCL 从入门到精通 (含 sglang-omni 实战)

> 配套仓库 [Awesome-ML-SYS-Tutorial](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial) 的 NCCL 学习笔记
> 全部 demo 在本目录 `demos/` 下, 即开即跑 (纯 Python 标准库, 无需 GPU/torch)

## 阅读顺序

| 层 | 主题 | 学完你能... |
|----|------|-----------|
| 第〇层 | 为什么需要 NCCL | 解释为什么多卡训练需要集合通信 |
| 第一层 | NCCL 基础 + Ring/Tree 算法 | 描述 Ring AllReduce 6 步做了什么 |
| 第二层 | torch.distributed API | 用代码调用 5 个核心 collective |
| 第三层 | MoE EP + All-to-All | 算 EP vs TP 通信量, 解释 DeepEP |
| **第四层** | **sglang-omni 里 NCCL 实战** | **读懂 NcclRelay 源码 + StageConfig + Relay 4 后端选择** |
| 第五层 | RL 训练→推理权重同步 + NCCL Hang | 选 4 条权重同步路径, 排查 NCCL hang |

> ⚠️ **PlantUML 渲染**: 本 README 内嵌的 ```plantuml 代码块需要 GitHub/GitLab 的 plantuml server (默认开启) 或本地 plantuml 工具才能渲染。如果你的 markdown 渲染器不支持, 每个图旁边都有 ASCII 文字版兜底。

---

## 第〇层: 为什么需要 NCCL

### 一个问题

模型规模 > 单卡显存 (例如 GPT-3 175B) 怎么办?

### 两种解法

横向扩展 (scale out), 多种并行策略都需要 GPU 互相通信:

- **DP (数据并行)**: 每卡一份完整模型, 跑不同 batch, 同步梯度
- **TP (张量并行)**: 把矩阵切成多份, 跨卡算
- **PP (流水线并行)**: 不同层放不同卡, 接力算
- **EP (专家并行)**: MoE 专用, 不同 expert 放不同卡

### 三个关键事实

1. **NCCL = NVIDIA Collective Communications Library** — NVIDIA 的集合通信库
2. **集合通信**: 不是 P2P, 是一组 GPU 一起做同步操作 (AllReduce / Broadcast 等)
3. **底层走 RDMA**: 跨节点时通过 InfiniBand/RoCE 网卡直接 DMA, 旁路 CPU

---

## 第一层: NCCL 基础 + Ring 算法

### 1.1 集合通信原语

| 操作 | 含义 | 典型用途 |
|------|------|---------|
| AllReduce | 所有 GPU 数据归约后广播 | DP 梯度同步 |
| Broadcast | 一个 GPU 数据发到所有 GPU | 权重初始化 |
| AllGather | 收集所有 GPU 数据拼接 | FSDP 重建参数 |
| ReduceScatter | 归约后分片给每 GPU | FSDP 梯度分片 |
| AllToAll | 每 GPU 把数据切片分给所有 GPU | MoE 路由 |
| Send/Recv | 点对点 | PP stage 间 |

**"AllReduce" 是什么意思?** — "Reduce" 是"收集到一个 root", "All"-Reduce 强调"所有 rank 都收到结果"。

### 1.2 数据布局 (重要! 先理解再看算法)

**核心事实**: Ring AllReduce 中, 每个 GPU 持有**整个数据的 1/N 切片**, 而不是"我持有某个 chunk"。

例子: 4 个 GPU, 12 个元素的总数据:
- GPU 0: 元素 [0, 1, 2] (前 1/4)
- GPU 1: 元素 [3, 4, 5]
- GPU 2: 元素 [6, 7, 8]
- GPU 3: 元素 [9, 10, 11]

```
GPU 0:  [0, 1, 2] | .  | .  | .
GPU 1:  .  | .  | .  | [3, 4, 5]   ← 等等, 错了!
```

不对。实际上**每个 rank 的数据按 slice 索引重排**, 第 i 个 slice 是在不同 rank 间流转的:

```
切分视角: 每 rank 把自己的 12 个元素切成 4 个 "slice"
  GPU 0:  slice0=[0,1,2]  slice1=[3,4,5]   slice2=[6,7,8]   slice3=[9,10,11]
  GPU 1:  slice0=[12,...] slice1=[15,...]  ...
```

Ring 算法在每个 rank 上对**相同 slice 索引**做 Reduce-Scatter, 然后 AllGather。

### 1.3 Ring AllReduce 流程

```plantuml
@startuml ring-allreduce
skinparam rectangle { RoundCorner 15 }
skinparam defaultTextAlignment center
title Ring AllReduce - 4 GPU, 12 个元素

rectangle "**Stage 1: Reduce-Scatter (3 步)**" #LightBlue {
  rectangle "Step 1\nrank r 发 slice[(r-s)%N]\n收到邻居, 累加到 slice[(r-s-1)%N]" as rs1
  rectangle "Step 2" as rs2
  rectangle "Step 3\n每 rank 持有完整求和结果的一个 slice" as rs3
  rs1 -down-> rs2
  rs2 -down-> rs3
}

rectangle "**Stage 2: AllGather (3 步)**" #LightGreen {
  rectangle "Step 4\n把每 rank 持有的 slice 广播" as ag1
  rectangle "Step 5" as ag2
  rectangle "Step 6\n所有 rank 持有完整归约结果" as ag3
  ag1 -down-> ag2
  ag2 -down-> ag3
}

rs3 -down-> ag1

note bottom of ag3
  • 总通信量: 单卡 2(N-1)/N × S ≈ 1.5S
  • 优点: 带宽利用率高, 负载均衡
  • 缺点: 延迟与 N 线性相关
end note
@enduml
```

**ASCII 兜底**:
```
Stage 1: Reduce-Scatter (3 步)
  Step 1: rank r 发 slice[(r-s)%N] → rank (r+1)%N
          rank r 收到 rank (r-1)%N 的 slice, 累加
  Step 2: ... (切片索引递减)
  Step 3: 每 rank 持有最终结果的一个 slice

Stage 2: AllGather (3 步)
  Step 4-6: 把各 rank 持有的 slice 互相复制

总通信量: 单卡 2(N-1)/N × S ≈ 1.5S
```

### 1.4 Tree / Double Binary Tree

```plantuml
@startuml tree-allreduce
skinparam rectangle { RoundCorner 15 }
skinparam defaultTextAlignment center
title Tree / Double Binary Tree

rectangle "**Tree 1 (聚合)**" #LightYellow {
  rectangle "Root" as R1 #Gold
  rectangle "Level 1" as L1
  rectangle "Level 2" as L2
  rectangle "Leaves (8 GPU)" as Leaves #FFE4B5
  R1 -down-> L1
  L1 -down-> L2
  L2 -down-> Leaves
}

rectangle "**Tree 2 (广播)**" #LightCyan {
  rectangle "Root" as R2 #Gold
  rectangle "Level 1" as L1b
  rectangle "Level 2" as L2b
  rectangle "Leaves" as Leavesb #FFE4B5
  R2 -down-> L1b
  L1b -down-> L2b
  L2b -down-> Leavesb
}

R1 -[hidden]right- R2

note as N1
  **Double Binary Tree (NCCL 2.4+):**
  • Tree 1 是内部节点的 GPU
    在 Tree 2 是叶子
  • 两树并行, 负载均衡
  • 24756 GPU 集群: Ring 180ms vs Tree 1ms
end note
@enduml
```

**NCCL 自动选算法**: 小规模优先 Ring, 大规模优先 Tree。仓库作者引用 [NCCL #471](https://github.com/NVIDIA/nccl/issues/471): NCCL 不会在同一通信里混用 Ring 和 Tree。

### 1.5 三个通信协议

NCCL 自动选协议:
- **Simple**: 基础
- **LL (Low Latency)**: 小数据量
- **LL128**: NVLink 环境下 93.75% 有效带宽

### 1.6 关键环境变量

```bash
# 强制选算法
NCCL_ALGO=RING        # 或 TREE

# 调试
NCCL_DEBUG=INFO
NCCL_DEBUG_SUBSYS=INIT,ENV,TUNING

# 限制 channel (保证 kernel launch 顺序与 CPU 调度一致)
NCCL_MAX_NCHANNELS=1

# IB 网络
NCCL_SOCKET_IFNAME=eth0
NCCL_IB_HCA=mlx5_0,mlx5_1
NCCL_IB_GID_INDEX=0
```

### 1.7 实战 Demo (纯 Python, 零依赖)

**文件**: `demos/layer1_ring_allreduce_sim.py`

```bash
cd demos && python3 layer1_ring_allreduce_sim.py
```

输出示例:
```
  [After Step 1]
  Rank 0: c0=[1, 2, 3] c1=[4, 5, 6] c2=[7, 8, 9] c3=[10010, 11011, 12012]
  Rank 1: c0=[11, 22, 33] c1=[40, 50, 60] c2=[70, 80, 90] c3=[100, 110, 120]
  ...
🎉 Ring AllReduce 完成, 所有 rank 持有相同的归约结果!
```

---

## 第二层: torch.distributed + NCCL 实战 API

### 2.1 进程组基础

```python
import torch.distributed as dist

# 全局进程组
dist.init_process_group(backend="nccl", rank=rank, world_size=N)

# 子进程组 (例如 TP=4 + DP=2 混合并行)
tp_group = dist.new_group(ranks=[0, 1, 2, 3])
dp_group = dist.new_group(ranks=[0, 4])
```

### 2.2 5 个核心原语

```plantuml
@startuml nccl-comm-primitives
skinparam rectangle { RoundCorner 15 }
skinparam defaultTextAlignment center
title NCCL 集合通信原语

rectangle "GPU 0\n[0, 1, 2, 3]" as G0 #FFE4B5
rectangle "GPU 1\n[10, 20, 30, 40]" as G1 #FFE4B5
rectangle "GPU 2\n[100, 200, 300, 400]" as G2 #FFE4B5
rectangle "GPU 3\n[1000, 2000, 3000, 4000]" as G3 #FFE4B5

rectangle "**AllReduce(SUM)**\n所有 GPU = [1111, 2222, 3333, 4444]" as AR #LightGreen
rectangle "**Broadcast(src=0)**\n所有 GPU = [0, 1, 2, 3]" as BC #LightBlue
rectangle "**AllGather**\n每 GPU = 完整拼接" as AG #LightYellow
rectangle "**ReduceScatter**\nGPU i = 求和后第 i 个分片" as RS #LightCyan
rectangle "**AllToAll**\n每 GPU 收: 一个来自各 rank 的切片" as AT #Lavender

G0 -down-> AR
G1 -down-> AR
G2 -down-> AR
G3 -down-> AR
@enduml
```

### 2.3 选型速查

| 场景 | 用什么 |
|------|--------|
| DP 梯度同步 | `all_reduce` |
| 权重初始化 | `broadcast` |
| FSDP 重建参数 | `all_gather` |
| FSDP 梯度分片 | `reduce_scatter` |
| MoE 路由 | `all_to_all` |
| PP stage 间 | `send` / `recv` |

### 2.4 实战 Demo (torch-free, CPU + TCP 模拟)

**文件**: `demos/layer2_distributed_primitives.py`

这是**完整的真实 collective 模式**, 但底层用 multiprocessing + TCP 代替 NCCL, 小白 clone 即跑, 不需要 GPU。

```bash
cd demos
python3 layer2_distributed_primitives.py allreduce
python3 layer2_distributed_primitives.py broadcast
python3 layer2_distributed_primitives.py allgather
python3 layer2_distributed_primitives.py reducescatter
python3 layer2_distributed_primitives.py newgroup
```

**真实 PyTorch 版本** (有 GPU 时) 只需替换底层实现:
```python
# 把 TCP send/recv 换成 NCCL collective
dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
```

输出示例 (allreduce):
```
[Rank 0] → [10]
[Rank 1] → [10]
[Rank 2] → [10]
[Rank 3] → [10]      ← 1+2+3+4 = 10
```

---

## 第三层: MoE EP + All-to-All

### 3.1 为什么 MoE 需要 EP

MoE 把 FFN 拆成 N 个 expert, 每个 token 通过 Gate 路由到 top-k 个。一个 LLM 有 256 个 expert, 单卡装不下 → EP (Expert Parallelism) 把 expert 拆到不同 GPU。

### 3.2 EP 的两次 All-to-All

```plantuml
@startuml moe-ep-alltoall
skinparam rectangle { RoundCorner 15 }
skinparam defaultTextAlignment center
title MoE EP: 两次 All-to-All

rectangle "输入: 4 个 token\nT0→Exp2, T1→Exp0\nT2→Exp3, T3→Exp1" as INPUT #FFE4B5
rectangle "**Step 1: Dispatch All-to-All**\n按路由分发到 expert rank" as DISPATCH #LightYellow
rectangle "中间状态\nRank0=[T1] Rank1=[T3]\nRank2=[T0] Rank3=[T2]" as MID #LightGreen
rectangle "**Step 2: Expert Compute**\n各 rank 独立算本地 expert" as COMPUTE #LightCyan
rectangle "**Step 3: Combine All-to-All**\n回传原 token 所属 rank" as COMBINE #Lavender
rectangle "输出: token 回到原 rank" as OUTPUT #FFE4B5

INPUT -down-> DISPATCH
DISPATCH -down-> MID
MID -down-> COMPUTE
COMPUTE -down-> COMBINE
COMBINE -down-> OUTPUT

note bottom of COMBINE
  通讯量:
  TP (Ring) ≈ 2S (与 k 无关)
  EP (A2A)  ≈ 2kS/N (k≪N 时小很多)
end note
@enduml
```

### 3.3 EP vs TP 通信量推导

设 N 个 GPU, 总激活 S = B·L·H, 每 token 激活 k 个 expert:

- **TP** (Ring AllReduce): 单卡 ≈ 2S, 与 k **无关** (哪怕 k=1 也同步全量激活)
- **EP** (Standard Exchange All-to-All): 单卡 ≈ 2kS/N

直觉: 当 k=1 时, EP 每 GPU 只发 1/N 数据, TP 发全量。当 k=N (退化), EP = TP。

**但 EP 的代价**:
1. TP 在 NVLink (900 GB/s), EP 跨节点 RDMA (50-100 GB/s), 差一个数量级
2. All-to-All 是 N² 个小连接, 握手/长尾延迟 > 实际传输
3. Hotspot Expert 负载不均

### 3.4 DeepEP: 绕开 NCCL

DeepSeek 自己实现 DeepEP:
- 绕过 NCCL 协议栈, PTX 级优化
- RDMA 直驱
- Stream-K: Dispatch 第一批 token 到达即启动计算 kernel, 通讯时间掩盖在计算里

### 3.5 实战 Demo (纯 Python)

**文件**: `demos/layer3_moe_alltoall.py`

4 个 rank, 每 rank 1 个 expert + 2 个 token, 演示完整两次 All-to-All。

```bash
cd demos && python3 layer3_moe_alltoall.py
```

输出:
```
[Dispatch 后]
  Rank 0: [T1(200)]
  Rank 1: [T3(400)]
  Rank 2: [T0(100)]
  Rank 3: [T2(300)]

[Combine 后]
  Rank 0: [T1(200), T0(300)]      ← T0, T1 回到 rank 0
  Rank 1: [T3(800), T2(1200)]
  Rank 2: (空)
  Rank 3: (空)
```

---

## 第四层: sglang-omni 里 NCCL 实战 ⭐

> **本层是仓库原文的核心, 也是本教程最重要的章节**。
> 代码引用自 `/root/gpufree-data/repos/sglang-omni/sglang_omni/`。

### 4.1 sglang-omni 是什么?

SGLang Omni 是 SGLang 的多 stage 推理框架, 把多模态模型 (Qwen3-Omni / Ming-Omni / Fish S2 Pro) 的解码拆成多个异构 stage (Thinker / Talker / Encoder / Code2Wav), 每个 stage 独立 SGLang Scheduler。

**NCCL 在 sglang-omni 里有 3 个用途**:

1. **Stage 内 TP**: 每个 stage 内部可能用 TP 切分大模型, TP 通信靠 NCCL
2. **Stage 进程组初始化**: `MultiProcessRunner` 给每个 stage 分配 NCCL 端口
3. **Relay 跨 stage 通信**: Relay 的 NCCL 后端用于跨节点 stage 间传 tensor

### 4.2 Relay: 数据面的 4 个后端

```plantuml
@startuml relay-architecture
skinparam rectangle { RoundCorner 15 }
skinparam defaultTextAlignment center
title sglang-omni Relay 4 后端

rectangle "Thinker Stage" as T #FFE4B5
rectangle "Talker Stage" as TK #FFE4B5
rectangle "Code2Wav Stage" as CW #FFE4B5

rectangle "**Relay 数据面**\n(传大 tensor)" as RELAY #LightYellow

rectangle "**SHM**\n同机零拷贝" as SHM #LightGreen
rectangle "**CUDA IPC**\n同进程零拷贝" as IPC #LightGreen
rectangle "**NCCL**\n跨节点集合通信\n(isend/irecv)" as NCCL #Lavender
rectangle "**Mooncake**\nRDMA 直驱" as MC #Lavender
rectangle "**Nixl**\n统一传输层" as NIXL #LightCyan

T -down-> RELAY
TK -down-> RELAY
CW -down-> RELAY

RELAY -down-> SHM
RELAY -down-> IPC
RELAY -down-> NCCL
RELAY -down-> MC
RELAY -down-> NIXL

note bottom of NCCL
  NCCL 用 dist.isend/irecv 异步发收
  按 send_ranks/recv_ranks 白名单限制
  Connection 类管 process group + barrier
end note
@enduml
```

**ASCII 兜底**:
```
Relay 4 后端:
  SHM:      同机共享内存零拷贝 (默认, 最快)
  CUDA IPC: 同进程 CUDA handle 零拷贝
  NCCL:     跨节点, 用 dist.isend/irecv + process group
  Mooncake: 跨节点 RDMA, 走 Mooncake TransferEngine
  Nixl:     NVIDIA 新统一传输层
```

### 4.3 NcclRelay 源码精读

**真实代码**: `/root/gpufree-data/repos/sglang-omni/sglang_omni/relay/nccl.py`

#### 4.3.1 Connection 类: 管 NCCL Process Group

```python
class Connection:
    """
    Manages NCCL Process Group connection with explicit send/recv topology.
    """
    def __init__(self, engine_id, rank, world_size, send_ranks, recv_ranks):
        self.rank = rank
        self.world_size = world_size
        self.send_ranks = send_ranks   # 白名单: 我可以发给哪些 rank
        self.recv_ranks = recv_ranks   # 白名单: 我可以从哪些 rank 收

        if not dist.is_initialized():
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            os.environ.setdefault("MASTER_PORT", "29500")
            # ...

            dist.init_process_group(
                "nccl",               # ← NCCL backend
                rank=rank,
                world_size=world_size,
                device_id=torch.device(f"cuda:{self.device_id}"),
            )

        self.group = dist.new_group(list(range(world_size)))
```

**关键点**:
- `send_ranks` / `recv_ranks` 是白名单 — 不在白名单的 rank 通信会被 warning
- 每个 Relay 实例有自己的 process group (不是全局 default)
- `device_id` 必须显式传入, 否则 NCCL 不知道用哪张卡

#### 4.3.2 NcclRelay 初始化: 显式 warmup

```python
@register_relay("nccl")
class NcclRelay(Relay):
    def __init__(self, engine_id, send_to_ranks, recv_from_ranks,
                 slot_size_mb=64, credits=2, device="cuda",
                 rank=None, world_size=2):
        # ...
        self.connection = Connection(engine_id, rank, world_size,
                                     send_ranks=send_to_ranks,
                                     recv_ranks=recv_from_ranks)
        self.allocator = CreditAllocator(credits=credits)  # 流控

        # barrier: 所有 rank 都连上了再走
        dist.barrier(group=self.connection.group)

        # **WARMUP**: 发收一个 dummy tensor, 触发 NCCL 拓扑初始化
        dummy_tensor = torch.tensor([1.0], device=f"cuda:{self.device_id}")
        for dst in self.connection.send_ranks:
            req = dist.isend(dummy_tensor, dst=dst, group=self.connection.group)
            req.wait()  # ← 同步等, 确保 NCCL 内部已 ready

        for src in self.connection.recv_ranks:
            req = dist.irecv(dummy_tensor, src=src, group=self.connection.group)
            req.wait()

        dist.barrier(group=self.connection.group)
```

**为什么需要 warmup?** — 第一次 NCCL 调用要做拓扑发现 + 选算法 + 建 QP, 慢且延迟不可控。预热一次让后续 isend/irecv 走快路径。

#### 4.3.3 put_async: 异步发送 tensor

```python
async def put_async(self, tensor, request_id=None, dst_rank=None):
    # 拿 credit (流控, 防下游积压)
    credit_id = await self.allocator.acquire_async()

    # NCCL 异步发送
    work_handle = dist.isend(
        tensor=tensor,
        dst=dst_rank,
        group=self.connection.group
    )

    # 把 tensor 元信息打包给 receiver
    payload = {
        "engine_id": self.engine_id,
        "agent_meta": self.connection.get_agent_metadata(),
        "transfer_info": {
            "size": tensor.numel() * tensor.element_size(),
            "device_id": self.device_id,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
        },
    }

    return PutOperation(
        connection=self.connection,
        work_handle=work_handle,
        tensor_ref=tensor,
        metadata=payload,
        on_completion_cb=lambda: self.allocator.release(credit_id),
    )
```

**关键 API**:
- `dist.isend(tensor, dst, group)` — 立即返回, 不阻塞 (异步)
- `work_handle.wait()` — 真正等传输完成
- `metadata` 是发出去给 receiver 的元信息 (tensor shape / dtype / device_id 等)
- credit 机制保证不会发出比下游能消费更多的 tensor

#### 4.3.4 get_async: 异步接收

```python
async def get_async(self, metadata, dest_tensor, request_id=None, src_rank=None):
    remote_engine_id = metadata["engine_id"]
    remote_agent_meta = metadata["agent_meta"]

    # 白名单检查: src_rank 必须在我的 recv_ranks 里
    if src_rank is None:
        src_rank = self.connection.ensure_remote_agent(
            remote_engine_id, remote_agent_meta
        )

    # NCCL 异步接收
    work = dist.irecv(
        tensor=dest_tensor,    # 接收目标 tensor (必须预先分配)
        src=src_rank,
        group=self.connection.group
    )

    return GetOperation(
        connection=self.connection,
        work_handle=work,
        dest_tensor=dest_tensor,
    )
```

### 4.4 Relay 注册机制

**真实代码**: `sglang_omni/relay/base.py`

```python
RELAY_REGISTRY: Dict[str, Type[Relay]] = {}

def register_relay(name: str):
    """@register_relay("nccl") class NcclRelay(Relay): ..."""
    def decorator(cls):
        RELAY_REGISTRY[name] = cls
        return cls
    return decorator

def create_relay(relay_type: str, **kwargs) -> Relay:
    """工厂: 根据 type 创建 Relay 实例, 自动过滤 kwargs"""
    # 动态 import 触发注册
    if relay_type == "nccl":
        from .nccl import NcclRelay
    elif relay_type == "shm":
        from .shm import ShmRelay
    # ...

    relay_cls = RELAY_REGISTRY[relay_type]
    sig = inspect.signature(relay_cls.__init__)
    valid_kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return relay_cls(**valid_kwargs)
```

**怎么用**:
```python
from sglang_omni.relay import create_relay

relay = create_relay("nccl",
    engine_id="thinker",
    send_to_ranks=[1],
    recv_from_ranks=[0],
    device="cuda:0",
    rank=0,
    world_size=2,
)
# 现在可以用 relay.put_async(tensor) / relay.get_async(meta, dest)
```

### 4.5 StageConfig + tp_size + MultiProcessRunner

**真实代码**: `examples/run_qwen3_omni_speech_server.py`

```python
# 启动命令 (从 examples docstring 抄的)
# python examples/run_qwen3_omni_speech_server.py \
#   --thinker-tp-size 2 --gpu-thinker-tp 0,1 \
#   --gpu-talker 1 --gpu-code2wav 1

config = Qwen3OmniSpeechPipelineConfig(
    model_path="Qwen/Qwen3-Omni-30B-A3B-Instruct",
    relay_backend=args.relay_backend,   # "shm" / "nccl" / "mooncake" / "nixl"
)

# thinker stage 用 TP=2
_set_stage_tp_size(config, "thinker", tp_size=2)
_set_stage_gpu(config, "thinker", gpu_ids=[0, 1])

# talker stage 用单卡
_set_stage_gpu(config, "talker", gpu_id=1)

# code2wav stage 用单卡
_set_stage_gpu(config, "code2wav", gpu_id=1)
```

**MultiProcessRunner** (在 `pipeline/mp_runner.py`) 做的事:

```python
# 简化版, 真实代码更长
def _build_stage_groups(stages_cfg, ...):
    nccl_port_counter = _NcclPortAllocator()  # ← 自动分配 NCCL 端口

    for stage_cfg in stages_cfg:
        tp_size = stage_cfg.tp_size          # 例: thinker.tp_size = 2
        gpu_ids = resolve_stage_gpu_ids(placement_plan, stage_cfg)

        # 只有 tp_size > 1 才需要 NCCL 端口 (TP 通信要建 process group)
        nccl_port = nccl_port_counter.allocate() if tp_size > 1 else None

        # 给 stage 启动 worker, 设 NCCL_PORT 环境变量
        # 这样 stage 内部 init_process_group 时就用分配的端口
        ...
```

**关键事实**:
- tp_size = 1 的 stage 不需要 NCCL 端口 (没有跨卡通信)
- tp_size > 1 时, MultiProcessRunner 自动从空闲端口池里分配
- 同一 stage 内的多个 TP rank 共享同一个 NCCL port (它们用 RANK 区分)

### 4.6 怎么选 Relay 后端?

```plantuml
@startuml relay-choice
skinparam rectangle { RoundCorner 15 }
skinparam defaultTextAlignment center
title Relay 后端选择流程

start

:Stage A 和 Stage B 的 GPU 位置?

if (在同一节点?) then (是)
  if (在同一进程?) then (是)
    #LightGreen:**CUDA IPC**\n零拷贝, 最快
  else (否)
    #LightGreen:**SHM**\n同机共享内存零拷贝
  endif
else (跨节点)
  if (需要弹性伸缩?) then (是)
    #LightYellow:**Mooncake**\nRDMA, 解耦生命周期
  else (否)
    if (节点数 < 几十?) then (是)
      #Lavender:**NCCL**\n默认, 成熟
    else (大量节点)
      #Lavender:**Nixl**\n(NCCL 大集群备选)
    endif
  endif
endif

stop
@enduml
```

**ASCII 兜底**:
```
同节点 + 同进程 → CUDA IPC (零拷贝, 最快)
同节点 + 跨进程 → SHM (共享内存, 零拷贝)
跨节点 + 需弹性 → Mooncake (RDMA, 解耦)
跨节点 + 小集群 → NCCL (默认)
跨节点 + 大集群 → Nixl
```

### 4.7 仓库作者对 Relay 的吐槽

> 引用自 `sglang-omni/README.md`:
> "4 个 Relay 后端 (shm, nccl, nixl, mooncake) 加起来 1600+ 行。它们之间明明共享大量 credit 管理、slot 分配和 cleanup 逻辑, 却几乎都是各写各的。`Relay` 基类只提供接口, 不提供真正可复用的共通实现, 抽象价值很有限。"

所以: 你看到的 Relay 4 后端**没有统一抽象**, 写 demo 时只挑一个后端学透就行。

### 4.8 速查: sglang-omni 里 NCCL 相关的 5 个真实文件

| 文件 | 作用 |
|------|------|
| `sglang_omni/relay/nccl.py` | `NcclRelay`, `Connection`, `PutOperation`, `GetOperation` |
| `sglang_omni/relay/base.py` | `Relay` 抽象类, `register_relay` 装饰器, `create_relay` 工厂 |
| `sglang_omni/pipeline/mp_runner.py` | `MultiProcessRunner`, `_NcclPortAllocator` (TP 端口分配) |
| `examples/run_qwen3_omni_speech_server.py` | 启动入口, `--relay-backend` 参数, tp_size 设置 |
| `sglang-omni/why-sglang-omni.md` | 设计哲学 (Stage 异构 / 调度解耦 / 通信分层) |

---

## 第五层: RL 训练→推理 + NCCL Hang 实战

### 5.1 4 条权重同步路径

```plantuml
@startuml weight-sync-paths
skinparam rectangle { RoundCorner 15 }
skinparam defaultTextAlignment center
title SGLang 训练→推理 权重同步 4 条路径

rectangle "训练端" as TRAIN #FFE4B5
rectangle "**路径 1: Disk**\nupdate_weights_from_disk" as P1 #LightGray
rectangle "**路径 2: CUDA IPC**\nupdate_weights_from_tensor\n同机零拷贝" as P2 #LightGreen
rectangle "**路径 3: NCCL broadcast**\nupdate_weights_from_distributed\n底层走 RDMA" as P3 #Lavender
rectangle "**路径 4: Mooncake**\ntransfer_sync (PR #17311)\n绕过 NCCL collective" as P4 #Gold
rectangle "SGLang 推理端" as SGL #FFE4B5

TRAIN -down-> P1
TRAIN -down-> P2
TRAIN -down-> P3
TRAIN -down-> P4
P1 -down-> SGL
P2 -down-> SGL
P3 -down-> SGL
P4 -down-> SGL

note bottom of P4
  ⚠️ 路径 4 仍在 PR 阶段 (Issue #17311)
  生产仍以 NCCL broadcast (路径 3) 为主
end note
@enduml
```

**路径选型**:
- 训练推理同机 → CUDA IPC (零拷贝最快)
- 训练推理分离多节点 → NCCL broadcast (成熟)
- 弹性 RL (频繁 scale) → Mooncake RDMA (解耦生命周期, 未来方向)
- 模型 checkpoint → Disk

### 5.2 NCCL Hang 调试流程

**典型现象**: 训练 1-2 天后, backward 91% 卡死, NCCL 死锁。

```plantuml
@startuml nccl-hang-debug
skinparam rectangle { RoundCorner 15 }
skinparam defaultTextAlignment center
title NCCL Hang 5 步调试流程

start

:1. 设置 NCCL_DEBUG=INFO\n+ TORCH_DISTRIBUTED_DEBUG=DETAIL;

:2. 加 cuda.synchronize()\n隔离 GPU 真卡 vs CPU race;

:3. 插 dist.barrier(device_ids=...)\n定位具体卡死的 step;

:4. 检查 process group\nbackend=nccl, world_size 一致?;

:5. 排查等价改动\nvllm→sglang / gloo→nccl;

note right
  NCCL hang 90% 不是 NCCL bug,
  是上层框架的 collective 调用不一致
end note

stop
@enduml
```

**仓库作者的 OpenRLHF 实战经验** (11 条 TODO):
1. 直接传 token ids 给 sglang (不再 tokenize)
2. 打印 token 开头/结尾, 检查特殊 token 处理
3. 打印 token 矩阵大小, 检查 padding 差异
4. 测试 main branch 是否复现
5. 测试不同 backend (nccl vs gloo)
6. 检查 vllm→sglang server args 映射
7. 检查 sampling params 映射
8. 查看 cache hit rate
9. 换设备测试, 排除环境问题
10. 检查 all_prompt_tokens 和 input token ids 区别
11. 打印每 step 时间, 看哪个 step 卡最久

### 5.3 关键调试技巧

```python
# ✅ 正确: 前后都加 sync
torch.cuda.synchronize()
time_begin = time.time()
dist.broadcast(tensor, src=0, group=group)
torch.cuda.synchronize()
time_end = time.time()

# ❌ 错误: 缺 sync, CPU race ahead, 永远显示 0.000s
time_begin = time.time()
dist.broadcast(tensor, src=0, group=group)  # 异步!
time_end = time.time()
```

另一个坑: `dist.barrier()` 必须指定 `device_ids`, 否则 CI 上会神秘 hang。

### 5.4 实战 Demo

**文件**: `demos/layer4_weight_sync_paths.py` — 4 条路径性能对比
**文件**: `demos/layer4_nccl_hang_demo.py` — NCCL hang 案例 + 调试流程

```bash
cd demos
python3 layer4_weight_sync_paths.py
python3 layer4_nccl_hang_demo.py
```

输出 (weight sync paths):
```
性能对比 (7B 模型, bf16 = 14 GB)
  路径 1 (Disk):          11.7 s
  路径 2 (CUDA IPC):      0.001 s  ← 同机最快
  路径 3 (NCCL):            2.8 s
  路径 4 (Mooncake RDMA):  0.14 s  ← 跨节点最快
```

---

## 附录 A: 所有 demo 速查

| 层 | 文件 | 依赖 | 用途 |
|----|------|------|------|
| 1 | `demos/layer1_ring_allreduce_sim.py` | 无 | Ring AllReduce 6 步模拟 |
| 2 | `demos/layer2_distributed_primitives.py` | multiprocessing (标准库) | 5 个 collective 真实调用模式 |
| 3 | `demos/layer3_moe_alltoall.py` | 无 | MoE 两次 All-to-All 模拟 |
| 4a | `demos/layer4_weight_sync_paths.py` | 无 | 4 条权重同步路径性能对比 |
| 4b | `demos/layer4_nccl_hang_demo.py` | 无 | NCCL hang 案例 + 调试流程 |

## 附录 B: 推荐延伸阅读

- [NCCL 官方仓库](https://github.com/NVIDIA/nccl) — 找 SHARP / 拓扑 benchmark
- [NCCL #471](https://github.com/NVIDIA/nccl/issues/471) — 解释 NCCL 不混用 Ring 和 Tree
- [NCCL #1123](https://github.com/NVIDIA/nccl/issues/1123) — All-gather 算法拓扑
- DeepSeek V3 Tech Report — DeepEP 设计
- Mooncake Transfer Engine 文档
- `sglang-omni/sglang_omni/relay/nccl.py` — 本教程第四层精读的源码
- `sglang-omni/examples/run_qwen3_omni_speech_server.py` — 启动脚本参考