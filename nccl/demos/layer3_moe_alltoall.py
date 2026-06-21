"""
MoE Expert Parallelism: All-to-All 模拟演示 (Layer 3)
====================================================

目标: 不依赖 torch.distributed, 用纯 Python 模拟 MoE 路由 + All-to-All,
      让小白理解 EP 的两次 All-to-All 在做什么。

场景:
  - 4 个 expert, 分布在 4 个 GPU (rank 0..3)
  - 每个 rank 持有 2 个 token
  - Token 通过 Gate 路由到不同的 expert

  Token0 (rank0) → Expert2 (rank2)
  Token1 (rank0) → Expert0 (rank0)
  Token2 (rank1) → Expert3 (rank3)
  Token3 (rank1) → Expert1 (rank1)

步骤:
  1. **Dispatch All-to-All**: 把 token 按路由分发到对应 expert rank
  2. **Expert Compute**:   每个 rank 独立计算本地 expert (这里省略)
  3. **Combine All-to-All**: 把 expert 输出回传给 token 原 rank

作者: 整理自 Awesome-ML-SYS-Tutorial 仓库
运行: python3 layer3_moe_alltoall.py
"""

def print_per_rank(label, contents):
    """打印所有 rank 当前持有的 token"""
    print(f"\n  [{label}]")
    for r, tokens in enumerate(contents):
        if not tokens:
            print(f"  Rank {r}: (空)")
        else:
            tok_str = ", ".join(f"{t['name']}({t['val']})" for t in tokens)
            print(f"  Rank {r}: [{tok_str}]")


def moe_dispatch(initial_tokens, routing, num_ranks):
    """
    模拟 Dispatch All-to-All
    输入: initial_tokens[r] = rank r 持有的 token 列表
          routing[token_name] = 目标 expert rank
    输出: dispatched[r] = 路由后 rank r 持有的 token 列表
    """
    dispatched = [[] for _ in range(num_ranks)]
    for r in range(num_ranks):
        for tok in initial_tokens[r]:
            target_rank = routing[tok["name"]]
            dispatched[target_rank].append(tok)
    return dispatched


def moe_combine(pre_compute, original_owners, num_ranks):
    """
    模拟 Combine All-to-All
    输入: pre_compute[r] = rank r 计算完 expert 后的 token 列表
          original_owners[token_name] = 该 token 原属的 rank
    输出: final[r] = rank r 最终拿回的所有 token (按原属 rank)
    """
    final = [[] for _ in range(num_ranks)]
    for r in range(num_ranks):
        for tok in pre_compute[r]:
            owner_rank = original_owners[tok["name"]]
            final[owner_rank].append(tok)
    return final


def expert_compute(tokens, expert_id):
    """模拟 expert 计算: 把 token 的值乘以 (expert_id + 1)"""
    for t in tokens:
        t["expert_id"] = expert_id
        t["val"] = t["val"] * (expert_id + 1)
        t["stage"] = "computed"
    return tokens


def main():
    NUM_RANKS = 4
    NUM_EXPERTS = 4  # expert 0..3 各在一个 rank 上

    # 初始: 每 rank 持有 2 个 token
    initial = [
        [{"name": "T0", "val": 100, "stage": "input"},
         {"name": "T1", "val": 200, "stage": "input"}],
        [{"name": "T2", "val": 300, "stage": "input"},
         {"name": "T3", "val": 400, "stage": "input"}],
        [],   # rank 2 初始无 token
        [],   # rank 3 初始无 token
    ]

    # Gate 路由: 每个 token 选一个 expert
    routing = {
        "T0": 2,  # Token0 → Expert2 (在 rank 2)
        "T1": 0,  # Token1 → Expert0 (在 rank 0)
        "T2": 3,  # Token2 → Expert3 (在 rank 3)
        "T3": 1,  # Token3 → Expert1 (在 rank 1)
    }
    original_owners = {"T0": 0, "T1": 0, "T2": 1, "T3": 1}

    print("=" * 70)
    print(" MoE Expert Parallelism: 两次 All-to-All 演示")
    print("=" * 70)
    print(f"\n设置: {NUM_RANKS} 个 rank, 每个 rank 持有 1 个 expert")
    print("路由:")
    for tok, exp in routing.items():
        print(f"  {tok} → Expert{exp} (rank {exp})")

    # ====== Stage 1: Dispatch All-to-All ======
    print("\n" + "=" * 70)
    print(" Stage 1: Dispatch All-to-All")
    print("=" * 70)
    print_per_rank("初始 (每个 rank 持有的 token)", initial)
    dispatched = moe_dispatch(initial, routing, NUM_RANKS)
    print_per_rank("Dispatch 后 (每个 rank 持有的 token)", dispatched)

    # ====== Stage 2: Expert Compute ======
    print("\n" + "=" * 70)
    print(" Stage 2: Expert Compute (各 rank 独立)")
    print("=" * 70)
    pre_combine = []
    for r in range(NUM_RANKS):
        # rank r 上的 expert r 处理到达的 token
        expert_id = r
        tokens = expert_compute(dispatched[r], expert_id)
        pre_combine.append(tokens)
    print_per_rank("Expert 计算后", pre_combine)

    # ====== Stage 3: Combine All-to-All ======
    print("\n" + "=" * 70)
    print(" Stage 3: Combine All-to-All")
    print("=" * 70)
    final = moe_combine(pre_combine, original_owners, NUM_RANKS)
    print_per_rank("Combine 后 (token 回到原 rank)", final)

    # ====== 验证 ======
    print("\n" + "=" * 70)
    print(" 验证")
    print("=" * 70)
    print("预期: rank 0 拿回 T0 (100*3) 和 T1 (200*1)")
    print("       rank 1 拿回 T2 (300*4) 和 T3 (400*2)")
    ok = True
    for r in range(NUM_RANKS):
        tokens = final[r]
        for t in tokens:
            print(f"  Rank {r} 拿到 {t['name']}: val={t['val']} "
                  f"(expert{t['expert_id']} 计算)")
        if r == 0 and len(tokens) == 2:
            t0 = next(t for t in tokens if t["name"] == "T0")
            t1 = next(t for t in tokens if t["name"] == "T1")
            assert t0["val"] == 300, f"T0 期望 300, 实际 {t0['val']}"
            assert t1["val"] == 200, f"T1 期望 200, 实际 {t1['val']}"
        if r == 1 and len(tokens) == 2:
            t2 = next(t for t in tokens if t["name"] == "T2")
            t3 = next(t for t in tokens if t["name"] == "T3")
            assert t2["val"] == 1200, f"T2 期望 1200, 实际 {t2['val']}"
            assert t3["val"] == 800, f"T3 期望 800, 实际 {t3['val']}"
    print("\n🎉 MoE EP 演示完成!")

    # ====== 通信量分析 ======
    print("\n" + "=" * 70)
    print(" 通信量分析: EP vs TP")
    print("=" * 70)
    print("  设: N = 4 ranks, k = 1 (每 token 选 1 个 expert), S = 每层总激活量")
    print()
    print("  TP (Ring AllReduce):  单卡 ≈ 2S      (与 k 无关, 哪怕 k=1 也同步全量)")
    print("  EP (All-to-All):      单卡 ≈ 2kS/N    (k=1 时 EP 比 TP 省 75%)")
    print()
    print("  但 EP 的代价:")
    print("    1. 跨节点走 RDMA (50-100 GB/s) 比 NVLink (900 GB/s) 慢一个数量级")
    print("    2. All-to-All 是 N² 个小连接, 握手/长尾延迟 > 实际传输")
    print("    3. Hotspot Expert 负载不均, 慢 rank 拖垮全集群")
    print()
    print("  → DeepSeek 的解法: DeepEP (绕开 NCCL, RDMA 直驱 + Stream-K 掩盖)")


if __name__ == "__main__":
    main()