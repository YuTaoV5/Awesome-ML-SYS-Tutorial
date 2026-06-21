"""
torch.distributed + NCCL 实战演示 (Layer 2) - torch-free 极简版
===============================================================

目标: 让小白看懂 torch.distributed 集合通信 API 的"调用模式",
      不需要 GPU, 不需要 torch。

设计:
  - 5 个 demo (allreduce / broadcast / allgather / reducescatter / newgroup)
  - 用 multiprocessing 模拟多 rank
  - 每个 rank 启动后立即 listen 一个固定端口
  - 用 Manager.dict() 做 rendezvous
  - collective 操作全部走 TCP

运行:
  python3 layer2_distributed_primitives.py allreduce
  python3 layer2_distributed_primitives.py broadcast
  python3 layer2_distributed_primitives.py allgather
  python3 layer2_distributed_primitives.py reducescatter
  python3 layer2_distributed_primitives.py newgroup

作者: 整理自 Awesome-ML-SYS-Tutorial 仓库
"""

import os
import sys
import time
import socket
import struct
import multiprocessing as mp


# =========================================================================
# 通信原语 (TCP, 模拟 NCCL)
# =========================================================================

def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class PeerServer:
    """每个 rank 启动一个 TCP server, 持续接收其他 rank 发来的数据
    把每条消息以 (src_rank, data) 形式塞到 inbound_queue
    """

    def __init__(self, port, inbound_queue, stop_event):
        self.port = port
        self.inbound_queue = inbound_queue
        self.stop_event = stop_event
        self.server = None

    def start(self):
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(("127.0.0.1", self.port))
        self.server.listen(32)
        # 后台 accept 循环
        self._run = True
        import threading
        self.thread = threading.Thread(target=self._accept_loop, daemon=True)
        self.thread.start()

    def _accept_loop(self):
        self.server.settimeout(0.1)
        while not self.stop_event.is_set():
            try:
                conn, _ = self.server.accept()
                hdr = b""
                while len(hdr) < 8:
                    chunk = conn.recv(8 - len(hdr))
                    if not chunk:
                        break
                    hdr += chunk
                if len(hdr) < 8:
                    conn.close()
                    continue
                src_rank, size = struct.unpack("!II", hdr)
                data = b""
                while len(data) < size:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    data += chunk
                conn.close()
                self.inbound_queue.put((src_rank, data))
            except socket.timeout:
                continue
            except Exception:
                continue

    def stop(self):
        self.stop_event.set()
        try:
            self.server.close()
        except Exception:
            pass


def _send_to(peers, dst_rank, src_rank, data: bytes):
    host, port = peers[dst_rank]
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(5)
    s.connect((host, port))
    s.sendall(struct.pack("!II", src_rank, len(data)) + data)
    s.close()


def _recv_from(inbound_queue, expected_src):
    """从队列里拿 expected_src 的消息
    用本地缓冲区存非目标消息, 避免丢失乱序到达的消息
    """
    if not hasattr(_recv_from, "_buffers"):
        _recv_from._buffers = {}
    buffer = _recv_from._buffers

    while True:
        # 先看本地缓冲区
        if expected_src in buffer:
            return buffer.pop(expected_src)
        # 否则阻塞等下一条
        import queue as _q
        try:
            src, data = inbound_queue.get(timeout=15)
        except _q.Empty:
            raise RuntimeError(f"超时未收到 rank {expected_src} 的消息")
        if src == expected_src:
            return data
        # 不是想要的, 暂存
        buffer[src] = data


# =========================================================================
# 5 个 demo
# =========================================================================

def run_allreduce(rank, world_size, init_data, peers, q):
    if rank == 0:
        all_data = [init_data[rank]]
        for src in range(1, world_size):
            raw = _recv_from(q, src)
            all_data.append(eval(raw.decode()))
        total = [sum(vals) for vals in zip(*all_data)]
        for dst in range(1, world_size):
            _send_to(peers, dst, rank, str(total).encode())
        return total
    else:
        _send_to(peers, 0, rank, str(init_data[rank]).encode())
        raw = _recv_from(q, 0)
        return eval(raw.decode())


def run_broadcast(rank, world_size, init_data, peers, q):
    if rank == 0:
        for dst in range(1, world_size):
            _send_to(peers, dst, rank, str(init_data[rank]).encode())
        return init_data[rank]
    else:
        raw = _recv_from(q, 0)
        return eval(raw.decode())


def run_allgather(rank, world_size, init_data, peers, q):
    if rank == 0:
        all_data = [init_data[rank]]
        for src in range(1, world_size):
            raw = _recv_from(q, src)
            all_data.append(eval(raw.decode()))
        for dst in range(1, world_size):
            _send_to(peers, dst, rank, str(all_data).encode())
        return all_data
    else:
        _send_to(peers, 0, rank, str(init_data[rank]).encode())
        raw = _recv_from(q, 0)
        return eval(raw.decode())


def run_reducescatter(rank, world_size, init_data, peers, q):
    if rank == 0:
        all_chunks = [init_data[rank]]
        for src in range(1, world_size):
            raw = _recv_from(q, src)
            all_chunks.append(eval(raw.decode()))
        total = [sum(vals) for vals in zip(*all_chunks)]
        for dst in range(1, world_size):
            _send_to(peers, dst, rank, str(total[dst]).encode())
        return total[0]
    else:
        _send_to(peers, 0, rank, str(init_data[rank]).encode())
        raw = _recv_from(q, 0)
        return eval(raw.decode())


def run_newgroup(rank, world_size, init_data, peers, q):
    group_peers = [0, 1] if rank in [0, 1] else [2, 3]
    is_leader = rank == group_peers[0]

    if is_leader:
        group_data = [init_data[rank]]
        for src in [p for p in group_peers if p != rank]:
            raw = _recv_from(q, src)
            group_data.append(eval(raw.decode()))
        total = [sum(vals) for vals in zip(*group_data)]
        for dst in [p for p in group_peers if p != rank]:
            _send_to(peers, dst, rank, str(total).encode())
        return total
    else:
        _send_to(peers, group_peers[0], rank, str(init_data[rank]).encode())
        raw = _recv_from(q, group_peers[0])
        return eval(raw.decode())


WORKERS = {
    "allreduce": run_allreduce,
    "broadcast": run_broadcast,
    "allgather": run_allgather,
    "reducescatter": run_reducescatter,
    "newgroup": run_newgroup,
}

INIT_DATA = {
    "allreduce":      [[1], [2], [3], [4]],  # 每 rank 一个 1 元素向量
    "broadcast":      [[100], [200], [300], [400]],  # 会被 broadcast 覆盖
    "allgather":      [[1], [10], [100], [1000]],
    "reducescatter":  [[0, 1, 2, 3], [10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]],
    "newgroup":       [[1], [2], [3], [4]],
}


# =========================================================================
# 每个 rank 跑这个
# =========================================================================

def worker_fn(rank, world_size, demo_name, rendezvous_list, all_ready_event, my_port):
    # 1. 创建 inbound queue 和 server
    q = mp.Queue()
    stop_event = mp.Event()
    server = PeerServer(my_port, q, stop_event)
    server.start()

    # 2. Rendezvous: 写自己的端点到 list (index = rank)
    rendezvous_list[rank] = ("127.0.0.1", my_port)
    # 让主进程有机会分发
    time.sleep(0.1)
    # 等所有 rank 都写好
    deadline = time.time() + 10
    while any(x is None for x in rendezvous_list):
        if time.time() > deadline:
            raise RuntimeError(f"rendezvous 超时, 当前: {list(rendezvous_list)}")
        time.sleep(0.05)
    # 等主进程 set 全局 ready event (确保 main 看到了我的端点)
    all_ready_event.wait(timeout=10)

    peers = {i: rendezvous_list[i] for i in range(world_size)}

    # 3. 执行 collective
    init_data = INIT_DATA[demo_name]
    worker = WORKERS[demo_name]
    try:
        result = worker(rank, world_size, init_data, peers, q)
        print(f"  [Rank {rank}] → {result}", flush=True)
    except Exception as e:
        print(f"  [Rank {rank}] ✗ 错误: {type(e).__name__}: {e}", flush=True)
    finally:
        server.stop()


def main():
    demo_name = sys.argv[1] if len(sys.argv) > 1 else "allreduce"
    if demo_name not in WORKERS:
        print(f"用法: {sys.argv[0]} [{'|'.join(WORKERS.keys())}]")
        sys.exit(1)

    world_size = 4
    manager = mp.Manager()
    rendezvous_list = manager.list([None] * world_size)
    all_ready_event = manager.Event()

    print("=" * 60)
    print(f" {demo_name} 演示 (torch-free, CPU + TCP 模拟)")
    print("=" * 60)
    print(f"启动 {world_size} 个 rank ...\n")

    ports = [_free_port() for _ in range(world_size)]

    procs = []
    for rank in range(world_size):
        p = mp.Process(target=worker_fn,
                       args=(rank, world_size, demo_name,
                             rendezvous_list, all_ready_event, ports[rank]))
        p.start()
        procs.append(p)

    # 等所有 worker 都把端点写好
    deadline = time.time() + 10
    while any(x is None for x in rendezvous_list):
        if time.time() > deadline:
            print(f"  [Main] rendezvous 等待超时, 当前: {list(rendezvous_list)}")
            break
        time.sleep(0.05)
    # 给一个 gap 让 server 真正 listen
    time.sleep(0.3)
    # 通知所有 worker 可以开始 collective
    all_ready_event.set()

    for p in procs:
        p.join(timeout=30)
        if p.is_alive():
            print(f"  [超时] worker 未完成")
            p.terminate()
            p.join()

    print(f"\n说明: 真实 PyTorch 版本只需要把 worker_fn 里的 collective")
    print(f"      操作替换为 torch.distributed.all_reduce / broadcast 等,")
    print(f"      并 init_process_group(backend='nccl') 即可。底层从 TCP")
    print(f"      换成 NCCL, 概念和调用模式完全一致。")


if __name__ == "__main__":
    main()