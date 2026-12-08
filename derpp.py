import heapq
import math
import random
from copy import deepcopy
from typing import List

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from _models import register_model
from _models._utils import BaseModel
from utils.tools import str_to_bool
from _networks.vit_prompt_hgp import VitHGP
from _networks.vit import VisionTransformer


# ============================================================
# GLOBAL EXPONENTIALLY WEIGHTED RESERVOIR MEMORY (DER++)
# ============================================================

class RingMemory:
    """
    Global fixed-capacity, exponentially weighted reservoir.

    Same mechanism as er5, but every entry also stores the logits:
        (priority, counter, sample, label, logits, task_id)

    priority = log(U) / exp(decay * t),  U ~ Uniform(0, 1)

    The `capacity` entries with the largest priorities are kept.
    """

    def __init__(self, capacity=1000, num_tasks=10, decay=0.1, device="cpu"):

        self.capacity = int(capacity)
        self.num_tasks = int(num_tasks)
        self.decay = float(decay)
        self.device = device

        if self.capacity <= 0:
            raise ValueError("Memory capacity must be positive")

        if self.num_tasks <= 0:
            raise ValueError("num_tasks must be positive")

        if self.decay < 0:
            raise ValueError("Memory decay must be non-negative")

        # Min-heap: the smallest priority is at memory[0].
        self.memory = []
        self.counter = 0

        # Total number of samples observed from each task.
        self.seen = {t: 0 for t in range(self.num_tasks)}

        print("\n" + "=" * 65)
        print("[DER++ GLOBAL WEIGHTED RESERVOIR INITIALIZATION]")
        print(f"Total capacity : {self.capacity}")
        print(f"Number of tasks: {self.num_tasks}")
        print(f"Decay lambda   : {self.decay}")
        print("-" * 65)
        print("Task retention weights:")

        for t in range(self.num_tasks):
            print(f"Task {t:2d} | Weight: {self.get_task_weight(t):.4f}")

        print("=" * 65 + "\n")

    def __len__(self):
        return len(self.memory)

    def get_task_weight(self, task_id):
        return math.exp(self.decay * int(task_id))

    @torch.no_grad()
    def add(self, inputs, labels, logits, task_id):

        task_id = int(task_id)

        if task_id < 0 or task_id >= self.num_tasks:
            raise ValueError(
                f"Invalid task ID {task_id}. "
                f"Expected a value between 0 and {self.num_tasks - 1}."
            )

        weight = self.get_task_weight(task_id)

        for xi, yi, zi in zip(inputs, labels, logits):

            self.seen[task_id] += 1

            u = max(random.random(), 1e-12)
            priority = math.log(u) / weight

            full = len(self.memory) >= self.capacity

            # Rejected sample: skip the tensor copies.
            if full and priority <= self.memory[0][0]:
                continue

            entry = (
                priority,
                self.counter,
                xi.detach().to(self.device).clone(),
                int(yi.item()),
                zi.detach().float().to(self.device).clone(),
                task_id,
            )
            self.counter += 1

            if full:
                heapq.heapreplace(self.memory, entry)
            else:
                heapq.heappush(self.memory, entry)

    @torch.no_grad()
    def sample(self, size, max_task):
        """Random batch from tasks < max_task: (inputs, labels, logits, task_ids)."""

        candidates = [e for e in self.memory if e[5] < int(max_task)]

        if len(candidates) == 0:
            return None

        chosen = random.sample(candidates, min(int(size), len(candidates)))

        xs = torch.stack([e[2] for e in chosen], dim=0)
        ys = torch.tensor([e[3] for e in chosen], dtype=torch.long, device=self.device)
        zs = torch.stack([e[4] for e in chosen], dim=0)
        ts = torch.tensor([e[5] for e in chosen], dtype=torch.long, device=self.device)

        return xs, ys, zs, ts

    def print_stats(self):

        stored_per_task = {t: 0 for t in range(self.num_tasks)}

        for entry in self.memory:
            stored_per_task[entry[5]] += 1

        print("\n" + "=" * 70)
        print("[DER++ MEMORY STATISTICS]")
        print("-" * 70)
        print(f"{'Task':<10}{'Stored':<15}{'Seen':<15}{'Weight':<15}")
        print("-" * 70)

        for t in range(self.num_tasks):
            print(
                f"{t:<10}"
                f"{stored_per_task[t]:<15}"
                f"{self.seen[t]:<15}"
                f"{self.get_task_weight(t):.4f}"
            )

        print("-" * 70)
        print(f"Total memory: {len(self.memory)} / {self.capacity}")
        print("=" * 70 + "\n")


# ============================================================
# DER++ MODEL
# ============================================================

@register_model("derpp_cifar10")
class Derpp5(BaseModel):

    def __init__(
        self,
        fabric,
        network: nn.Module,
        device: str,
        batch_size: int,
        optimizer: str = "AdamW",
        lr: float = 3e-4,
        wd_reg: float = 0,
        avg_type: str = "weighted",
        linear_probe: str_to_bool = False,
        snr: float = 0.0,
        slca: str_to_bool = False,
        buffer_size: int = 1000,
        alpha: float = 0.2,
        beta: float = 0.5,
        num_tasks: int = 10,
        memory_decay: float = 0.1,
    ) -> None:

        if isinstance(network, VitHGP):

            for n, p in network.named_parameters():
                p.requires_grad = "prompt" in n or "last" in n

            params = [
                {"params": network.last.parameters()},
                {"params": network.prompt.parameters()},
            ]
            super().__init__(fabric, network, device, optimizer, lr, wd_reg, params=params)

        elif isinstance(network, VisionTransformer):

            params_backbone = []
            params_head = []

            for n, p in network.named_parameters():
                p.requires_grad = True
                if "head" in n or "classifiers" in n:
                    params_head.append(p)
                else:
                    params_backbone.append(p)

            if slca:
                params = [{"params": params_backbone, "lr": lr / 100}, {"params": params_head}]
            else:
                params = [{"params": params_head}, {"params": params_backbone}]

            super().__init__(fabric, network, device, optimizer, lr, wd_reg, params=params)

        else:
            super().__init__(fabric, network, device, optimizer, lr, wd_reg, snr=snr)

        self.avg_type = avg_type
        self.do_linear_probe = linear_probe
        self.done_linear_probe = False
        self.slca = slca
        self.snr = snr
        self.noise = True  # OTA channel noise ON
        self.lr = lr
        self.wd = wd_reg
        self.optimizer_str = optimizer
        self.batch_size = batch_size
        self.alpha = alpha
        self.beta = beta
        self.num_tasks = num_tasks
        self.transform = None

        self.memory = RingMemory(
            capacity=500,
            num_tasks=num_tasks,
            decay=memory_decay,
            device=self.device,
        )

        print(f"[DER++] Global weighted reservoir initialized | alpha={alpha} beta={beta}")
        print(f"snr value is {self.snr} ***********")

    # --------------------------------------------------------
    # REPLAY FORWARD: each sample goes through its own task head
    # --------------------------------------------------------

    def _replay_forward(self, buf_inputs, buf_logits, buf_task_ids):

        buf_outputs = torch.zeros_like(buf_logits)

        for t in buf_task_ids.unique():
            idx = buf_task_ids == t
            out = self.network(buf_inputs[idx], task_id=int(t.item()))
            buf_outputs[idx] = out.to(buf_outputs.dtype)

        return buf_outputs

    def observe(self, inputs: torch.Tensor, labels: torch.Tensor, task_id, update: bool = True) -> tuple:

        self.optimizer.zero_grad()

        with self.fabric.autocast():

            # 1. Current task loss
            logits = self.network(inputs, task_id=task_id)
            loss = self.loss(logits, labels)

            # 2. Logit replay (alpha, MSE)
            if self.alpha > 0 and task_id > 0:
                mem = self.memory.sample(self.batch_size, task_id)
                if mem is not None:
                    buf_inputs, _, buf_logits, buf_task_ids = mem
                    buf_outputs = self._replay_forward(buf_inputs, buf_logits, buf_task_ids)
                    loss = loss + self.alpha * F.mse_loss(buf_outputs, buf_logits)

            # 3. Label replay (beta, CE) on an independent draw
            if self.beta > 0 and task_id > 0:
                mem = self.memory.sample(self.batch_size, task_id)
                if mem is not None:
                    buf_inputs, buf_labels, buf_logits, buf_task_ids = mem
                    buf_outputs = self._replay_forward(buf_inputs, buf_logits, buf_task_ids)
                    loss = loss + self.beta * self.loss(buf_outputs, buf_labels)

        if update:
            self.fabric.backward(loss)
            self.optimizer.step()

        # 4. Store current samples with their logits
        self.memory.add(inputs, labels, logits.detach(), task_id)

        with torch.no_grad():
            preds = torch.argmax(logits, dim=1)

        return loss.item(), preds

    def begin_task(self, task_id: int = 0):

        self.current_task = task_id

        print(f"\n[DER++] Starting Task {task_id}")
        print(f"[DER++] Existing memory: {len(self.memory)} / {self.memory.capacity}")
        self.memory.print_stats()

        if self.do_linear_probe:
            self.done_linear_probe = False

    def end_task_server(self, client_info: List[dict] = None):
        super().end_task_server(client_info)
        train_status = self.network.training
        self.checkpoint = deepcopy(self.network.eval())
        self.network.train(train_status)

    def ota_aggregate_single_noise(self, global_model, client_states, device):
        """
        client_states: list of client state_dicts (no model copies needed).

        Transmitted vector = all model parameters (incl. frozen), flattened to d dims.
            y = sum_k Delta_k + w,   w ~ N(0, sigma^2 I_d),  sigma^2 = P / SNR
            global <- global + y / (K * sqrt(p_t))        (p_t = 1 here)
        Floating-point buffers (BN stats etc.) are averaged without noise.
        """
        K = len(client_states)
        if K == 0:
            return global_model, 1.0

        # ---------------- 1. OTA config ----------------
        p_t = 1.0
        P = 1.0
        snr_db = float(self.snr)
        snr_linear = 10.0 ** (snr_db / 10.0)
        sigma = math.sqrt(P / snr_linear)

        # ---------------- 2. Parameter keys ----------------
        global_state = global_model.state_dict()

        # Unwrap Fabric / DDP wrappers
        base_model = global_model
        while True:
            if hasattr(base_model, "_forward_module"):
                base_model = base_model._forward_module
            elif hasattr(base_model, "module"):
                base_model = base_model.module
            else:
                break

        parameter_names = {name for name, _ in base_model.named_parameters()}
        parameter_keys = [k for k in global_state.keys() if k in parameter_names]

        if not parameter_keys:
            raise RuntimeError(
                "No model parameters matched between named_parameters() "
                "and state_dict(). Check Fabric/DDP model unwrapping."
            )

        new_state = {}

        # ---------------- 3. Superposed delta, flattened ----------------
        flat_parts = []
        for key in parameter_keys:
            g = global_state[key].float().to(device)
            acc = torch.zeros_like(g)
            for cs in client_states:
                acc += cs[key].float().to(device) - g
            flat_parts.append(acc.reshape(-1))

        flat_sum = torch.cat(flat_parts)            # (d,)
        del flat_parts

        # ---------------- 4. ONE noise vector over the whole d-dim vector ----------------
        if getattr(self, "noise", True):
            flat_noise = torch.randn_like(flat_sum) * sigma
        else:
            flat_noise = torch.zeros_like(flat_sum)

        # flat_received = (flat_sum + flat_noise) / (K * math.sqrt(p_t))
        flat_received = (flat_sum /K) +flat_noise
        print(
            f"OTA flat: d={flat_sum.numel()}, K={K}, snr_db={snr_db}, sigma={sigma:.4f}, "
            f"delta_norm={(flat_sum / K).norm():.4f}, "
            f"noise_norm={(flat_noise / (K * math.sqrt(p_t))).norm():.4f}"
        )

        # ---------------- 5. Slice back per tensor ----------------
        pointer = 0
        for key in parameter_keys:
            g = global_state[key]
            n = g.numel()
            recv = flat_received[pointer:pointer + n].view_as(g)
            new_state[key] = (g.float().to(device) + recv).to(g.dtype)
            pointer += n

        # ---------------- 6. Buffers: plain average, no noise ----------------
        for key, g in global_state.items():
            if key in new_state:
                continue
            if g.is_floating_point():
                vals = torch.stack([cs[key].float().to(device) for cs in client_states], dim=0)
                new_state[key] = vals.mean(dim=0).to(g.dtype)
            else:
                new_state[key] = g.clone()          # e.g. num_batches_tracked

        global_model.load_state_dict(new_state, strict=True)
        return global_model, p_t

    def end_round_server(self, client_info: List[dict],task=0):
        if len(client_info) == 0:
            return

        total_samples = sum(c["num_train_samples"] for c in client_info)

        avg_state = {}

        for key in client_info[0]["state_dict"].keys():
            avg_state[key] = sum(
                (c["state_dict"][key] * (c["num_train_samples"] / total_samples))
                for c in client_info
            )

        self.network.load_state_dict(avg_state, strict=True)

    def begin_round_client(self, dataloader: DataLoader, server_info: dict, task_id=0, task=None):

        if task is not None:
            task_id = task

        # The replay memory is NOT loaded from the server.
        self.network.load_state_dict(server_info["state_dict"], strict=True)

        if self.do_linear_probe and not self.done_linear_probe:
            optimizer = self.optimizer_class(self.network.parameters(), lr=self.lr, weight_decay=self.wd)
            self.optimizer = self.fabric.setup_optimizers(optimizer)
            self.linear_probe(dataloader, task_id)
            self.done_linear_probe = True

        OptimizerClass = getattr(torch.optim, self.optimizer_str)
        self.optimizer_class = OptimizerClass
        optimizer = OptimizerClass(self.network.parameters(), lr=self.lr, weight_decay=self.wd)
        self.optimizer = self.fabric.setup_optimizers(optimizer)

    def get_client_info(self, dataloader: DataLoader):
        return {
            "state_dict": self.network.state_dict(),
            "num_train_samples": len(dataloader.dataset),
        }

    def end_round_client(self, dataloader: DataLoader, task=0):
        super().end_round_client(dataloader)
        self.optimizer = None

    def get_server_info(self):
        return {"state_dict": self.network.state_dict()}

    def to(self, device):
        self.network.to(device)
        return self
