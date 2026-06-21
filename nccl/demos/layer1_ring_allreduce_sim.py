"""
NCCL Ring AllReduce 原理演示 (Layer 1) - 正确版
================================================

目标: 不依赖 torch.distributed, 用纯 Python 手写 Ring AllReduce 算法,
      让小白看懂"每步在做什么"。

核心理解:
  真实场景中, 每个 GPU 持有数据的 1/N 切片:
    GPU 0: data[0:N/4]
    GPU 1: data[N/4:N/2]
    GPU 2: data[N/2:3N/4]
    GPU 3: data[3N/4:N]
  目标: 每 GPU 持有 sum(GPU0, GPU1, GPU2, GPU3) 的完整结果

  Ring AllReduce 分两步:
    1. Reduce-Scatter (N-1 步): 每 GPU 持有最终结果的 1/N 切片
    2. AllGather       (N-1 步): 把 1/N 切片广播到所有 GPU

  第 s 步 (rank r):
    send_slice = (r - s) % N      # 把哪个切片发出去
    recv_slice = (r - s - 1) % N  # 接收后累加到哪个切片

作者: 整理自 Awesome-ML-SYS-Tutorial 仓库
运行: python3 layer1_ring_allreduce_sim.py
"""

def vec_add(a, b):
    return [x + y for x, y in zip(a, b)]


def split_into_N(data, n):
    """把 list data 切成 n 等份"""
    L = len(data)
    chunk_size = L // n
    return [data[i*chunk_size:(i+1)*chunk_size] for i in range(n)]


def print_state(slices_per_rank, N, label=""):
    """打印所有 rank 的当前状态 (每行一个 rank, 每列一个 slice)"""
    if label:
        print(f"\n  [{label}]")
    for r in range(N):
        parts = []
        for i, s in enumerate(slices_per_rank[r]):
            parts.append(f"c{i}={s}")
        print(f"  Rank {r}: " + " ".join(parts))


def ring_reduce_scatter(slices_per_rank, N, verbose=True):
    """
    第一阶段: Reduce-Scatter
    slices_per_rank[r][i] = rank r 当前持有的第 i 个切片
    """
    if verbose:
        print("\n" + "=" * 70)
        print(f" 第一阶段: Reduce-Scatter ({N-1} 步)")
        print("=" * 70)

    for s in range(N - 1):
        # 每个 rank 同时:
        #   1. 把 slices[(r-s)%N] 发给 rank (r+1)%N
        #   2. 从 rank (r-1)%N 接收, 累加到 slices[(r-s-1)%N]
        send_payloads = {}
        for r in range(N):
            send_idx = (r - s) % N
            send_to = (r + 1) % N
            send_payloads[send_to] = slices_per_rank[r][send_idx][:]

        new_states = [row[:] for row in slices_per_rank]
        for r in range(N):
            recv_idx = (r - s - 1) % N
            new_states[r][recv_idx] = vec_add(
                slices_per_rank[r][recv_idx],
                send_payloads[r]
            )
        slices_per_rank = new_states

        if verbose:
            print_state(slices_per_rank, N, label=f"After Step {s+1}")

    # 完成时, rank r 持有最终归约结果的切片 (r+1) % N
    return slices_per_rank


def ring_allgather(slices_per_rank, N, verbose=True):
    """
    第二阶段: AllGather
    把每 GPU 持有的最终 1/N 切片广播到所有 GPU
    """
    if verbose:
        print("\n" + "=" * 70)
        print(f" 第二阶段: AllGather ({N-1} 步)")
        print("=" * 70)

    for s in range(N - 1):
        # rank r 在第 s 步发送它持有的哪个切片?
        # Reduce-Scatter 后, rank r 持有 slices[(r+1)%N] = 最终结果的切片 (r+1)%N
        # AllGather 第 0 步: 发 (r+1)%N
        # AllGather 第 s 步: 发 (r+1-s)%N
        send_payloads = {}
        for r in range(N):
            send_idx = (r + 1 - s) % N
            send_to = (r + 1) % N
            send_payloads[send_to] = slices_per_rank[r][send_idx][:]

        new_states = [row[:] for row in slices_per_rank]
        for r in range(N):
            recv_idx = (r - s) % N  # = (r + 1 - s - 1) % N
            new_states[r][recv_idx] = send_payloads[r][:]
        slices_per_rank = new_states

        if verbose:
            print_state(slices_per_rank, N, label=f"After Step {s+1}")
    return slices_per_rank


def main():
    N = 4

    # 真实场景: 每 GPU 持有 1/N 数据
    # 总数据 12 个元素, 每 GPU 持有 3 个元素
    rank0_full = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    rank1_full = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
    rank2_full = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200]
    rank3_full = [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000]

    # 每个 rank 把自己的数据切成 N 片 (1/N 切片是 slice[N/N] = slice[1])
    # 我们关心的是第 i 个切片的位置
    rank0_slices = split_into_N(rank0_full, N)
    rank1_slices = split_into_N(rank1_full, N)
    rank2_slices = split_into_N(rank2_full, N)
    rank3_slices = split_into_N(rank3_full, N)

    states = [rank0_slices, rank1_slices, rank2_slices, rank3_slices]

    print("=" * 70)
    print(" Ring AllReduce 演示 (纯 Python, 4 个 GPU 模拟)")
    print("=" * 70)
    print("\n总数据长度 = 12, 每个 rank 持有全部 12 个元素的 1/4")
    print("为了演示, 每个 rank 的全数据被切成 4 个切片 (c0..c3)")
    print("但 Ring 算法只看每个 rank 的第 i 个切片怎么流转")

    print_state(states, N, label="初始")
    expected_full = vec_add(vec_add(rank0_full, rank1_full), vec_add(rank2_full, rank3_full))
    print(f"\n期望: 所有 rank 最终持有全部 12 个元素的求和结果")
    print(f"       {expected_full}")

    # 第一阶段
    states = ring_reduce_scatter(states, N)

    # 第二阶段
    states = ring_allgather(states, N)

    # 验证
    print("\n" + "=" * 70)
    print(" 验证")
    print("=" * 70)
    # 把每个 rank 的 4 个 slice 拼回完整数据
    all_ok = True
    for r in range(N):
        full = []
        for i in range(N):
            full.extend(states[r][i])
        ok = full == expected_full
        status = "✓ 正确" if ok else "✗ 错误"
        print(f"  Rank {r}: {status}")
        print(f"    拼回: {full}")
        if not ok:
            print(f"    期望: {expected_full}")
            all_ok = False

    if all_ok:
        print("\n🎉 Ring AllReduce 完成, 所有 rank 持有相同的归约结果!")

    # 通信量分析
    print("\n" + "=" * 70)
    print(" 通信量分析")
    print("=" * 70)
    S = 12  # 单卡总数据
    ring_per_gpu = 2 * (N - 1) / N * S
    a2a_per_gpu = N * S
    print(f"  N = {N} GPU")
    print(f"  S = {S} (单卡总数据元素)")
    print(f"  Ring AllReduce 单卡通信量 = 2(N-1)/N × S = {ring_per_gpu:.1f}")
    print(f"  All-to-All      单卡通信量 = N × S            = {a2a_per_gpu}")
    print(f"  Ring 比 All-to-All 节省 {(a2a_per_gpu - ring_per_gpu)/a2a_per_gpu*100:.0f}%")


if __name__ == "__main__":
    main()