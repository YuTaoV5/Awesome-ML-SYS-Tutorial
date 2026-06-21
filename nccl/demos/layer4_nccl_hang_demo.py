"""
NCCL Hang 调试流程演示 (Layer 4)
================================

目标: 用一个最小化的 "模拟分布式训练" 例子, 展示 NCCL hang 的常见成因
      (rank 不匹配、参数顺序错、缺 sync 等), 并演示排查思路。

这是模拟 (不真起多进程), 但能让小白直观看到 "为啥会 hang"。

运行: python3 layer4_nccl_hang_demo.py
"""

import time


def print_phase(title):
    print(f"\n{'=' * 70}")
    print(f" {title}")
    print(f"{'=' * 70}")


def simulate_training_step(world_size, hang_at_percent, hang_reason):
    """
    模拟一次训练 step
    在 hang_at_percent 处卡死, 打印 hang 原因
    """
    print(f"\n[World {world_size}] 开始训练 step ...")
    print(f"  [0%] 读取 batch")
    time.sleep(0.05)
    print(f"  [10%] forward pass")
    time.sleep(0.05)
    print(f"  [50%] loss 计算")
    time.sleep(0.05)
    print(f"  [60%] backward pass 开始")

    # 模拟 backward 中的 NCCL 调用
    phases = [70, 80, 85, 88, 91, 95, 100]
    for pct in phases:
        time.sleep(0.02)
        if pct == hang_at_percent:
            print(f"  [{pct}%] ⛔ 卡住! 原因: {hang_reason}")
            print(f"  [{pct}%]     → 等待 NCCL AllReduce 完成, 但永远等不到")
            return False
        print(f"  [{pct}%] NCCL AllReduce OK")

    print(f"  [100%] optimizer step")
    return True


# =========================================================================
# Hang 案例 1: rank 不匹配 (经典 deadlock)
# =========================================================================

def case_rank_mismatch():
    print_phase("Hang 案例 1: Rank 不匹配 (经典 deadlock)")
    print("场景: 训练端 4 卡, 推理端 SGLang 用了 8 卡建 NCCL group")
    print("      训练 rank 0 调用 broadcast, 但 group 里另外 7 个 rank 没调用")
    print("      → NCCL 死等永远不会到的对端")
    print()
    print("模拟日志 (实际生产中):")
    print("  NCCL INFO broadcast : op count 0 -> 1")
    print("  Rank 0 调用 dist.broadcast(tensor, src=0, group=group)")
    print("  Rank 0 等待其他 7 个 rank 一起调用 ... 永远等不到")
    print()
    print("排查方法:")
    print("  ✓ 检查 init_process_group 的 world_size 是否和实际 rank 数匹配")
    print("  ✓ NCCL_DEBUG=INFO 看每个 rank 的 op count")


# =========================================================================
# Hang 案例 2: 集合通信操作不一致 (某 rank 调了 AllReduce, 某 rank 调了 Broadcast)
# =========================================================================

def case_op_mismatch():
    print_phase("Hang 案例 2: 集合通信操作类型不一致")
    print("场景: 训练端用 all_reduce 做梯度同步, 但某个 rank 被某个条件")
    print("      跳过, 直接做了 reduce")
    print()
    print("  Rank 0: all_reduce(grad)")
    print("  Rank 1: all_reduce(grad)")
    print("  Rank 2: reduce(grad, dst=0)   ← 不一致!")
    print("  Rank 3: all_reduce(grad)")
    print()
    print("  → NCCL collective 要求所有 rank 调同一 op, 否则死锁")


# =========================================================================
# Hang 案例 3: 缺 cuda.synchronize() 导致时间测量失真
# =========================================================================

def case_no_sync():
    print_phase("Hang 案例 3: 缺 cuda.synchronize() 导致测量失真")
    print("实际: NCCL broadcast 只花了 0.5s, 但因为没 sync, CPU 端")
    print("     在 broadcast 发起后立刻 print('耗时 0.000s') 然后继续")
    print("     等真正的 GPU 操作完成时, 后面的代码已经跑了")
    print()
    print("  ❌ 错误写法 (sglang online-update-weights 实际踩过的坑):")
    print("    time_begin = time.time()")
    print("    dist.broadcast(tensor, src=0, group=group)  # 异步!")
    print("    time_end = time.time()")
    print("    print(f'broadcast took {time_end - time_begin:.3f}s')  # 输出 0.000s")
    print()
    print("  ✓ 正确写法:")
    print("    torch.cuda.synchronize()  # 等所有 CUDA 操作完成")
    print("    time_begin = time.time()")
    print("    dist.broadcast(tensor, src=0, group=group)")
    print("    torch.cuda.synchronize()")
    print("    time_end = time.time()")


# =========================================================================
# Hang 案例 4: OpenRLHF + DeepSpeed 真实场景 (仓库作者实战经验)
# =========================================================================

def case_openrlhf_hang():
    print_phase("Hang 案例 4: OpenRLHF + DeepSpeed 实战 (仓库作者)")
    print("现象: 训练 1-2 天后, backward 到 91% 卡死, NCCL 死锁")
    print("仓库作者列了 11 条 TODO:")
    print()
    todos = [
        "1. 直接传 token ids 给 sglang (不要再 tokenize 一次)",
        "2. 打印 token 开头/结尾, 检查 vllm 和 sglang 处理特殊 token 区别",
        "3. 打印 token 矩阵大小, 看是否有 padding 差异",
        "4. 测试 main branch 是否复现 (排除自己改错)",
        "5. 测试不同 backend (nccl vs gloo)",
        "6. 检查 vllm→sglang 的 server args 映射是否完整",
        "7. 检查 sampling params 映射是否正确",
        "8. 查看 cache hit rate, 看性能是否有提升空间",
        "9. 换一台设备测试, 排除环境/驱动问题",
        "10. 检查 all_prompt_tokens 和 input token ids in engine outputs 的区别",
        "11. 打印每 step 的 input tensor size 和时间, 看哪个 step 卡最久",
    ]
    for t in todos:
        print(f"  {t}")
    print()
    print("最终可能原因: 不等价的 vllm→sglang 映射, 导致两边 tensor")
    print("             实际大小不同, NCCL collective 在某 step 对不上 → 死锁")


# =========================================================================
# 调试流程
# =========================================================================

def debug_flowchart():
    print_phase("NCCL Hang 调试流程 (5 步)")
    print("""
  ┌─────────────────────────────────────────────────────┐
  │ 1. 设置 NCCL_DEBUG=INFO + TORCH_DISTRIBUTED_DEBUG= │
  │    DETAIL (把每个 op, 每个 rank 的状态都打印出来)   │
  └──────────────────────┬──────────────────────────────┘
                         ↓
  ┌─────────────────────────────────────────────────────┐
  │ 2. 用 cuda.synchronize() 隔离 GPU 真卡 vs CPU race │
  │    (确认不是测量问题)                                │
  └──────────────────────┬──────────────────────────────┘
                         ↓
  ┌─────────────────────────────────────────────────────┐
  │ 3. 在 hang step 前后插 dist.barrier(device_ids=...)│
  │    注意: 不指定 device_ids 在 CI 会神秘 hang!       │
  └──────────────────────┬──────────────────────────────┘
                         ↓
  ┌─────────────────────────────────────────────────────┐
  │ 4. 检查 process group: backend=nccl ✓             │
  │    init_method ✓  world_size 一致 ✓                 │
  └──────────────────────┬──────────────────────────────┘
                         ↓
  ┌─────────────────────────────────────────────────────┐
  │ 5. 排查等价改动: vllm→sglang / gloo→nccl 等       │
  │    框架替换时, 两边调用必须 100% 等价               │
  └─────────────────────────────────────────────────────┘
    """)


def main():
    print("=" * 70)
    print(" NCCL Hang 调试流程演示")
    print("=" * 70)
    print("来源: Awesome-ML-SYS-Tutorial 仓库作者实战经验")
    print()
    print("本演示用纯文字 + ASCII 流程图, 不真起多进程,")
    print("目的是让小白理解 hang 的常见成因 + 排查套路。")

    case_rank_mismatch()
    case_op_mismatch()
    case_no_sync()
    case_openrlhf_hang()
    debug_flowchart()

    print("\n" + "=" * 70)
    print(" 关键 takeaways")
    print("=" * 70)
    print("  • NCCL hang 90% 是 collective 调用不一致 (rank/op/参数)")
    print("  • NCCL hang 90% 不是 NCCL 的 bug, 是上层框架的 bug")
    print("  • 多打 log, 多 sync, 多对比 vllm/sglang 等价性")
    print("  • 实在不行找框架核心开发者一起 debug (作者就这么干的)")


if __name__ == "__main__":
    main()