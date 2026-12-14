"""Small, CPU-testable Task31 Dr.GRPO primitives."""
from __future__ import annotations
import torch


class FrozenRandomBatchStream:
    """Seeded torch.randperm epochs, matching RandomSampler + drop_last semantics."""
    def __init__(self, n: int, batch_size: int, seed: int = 0):
        if n < batch_size or batch_size < 1:
            raise ValueError("invalid dataset/batch size")
        self.n, self.batch_size = int(n), int(batch_size)
        self.generator = torch.Generator(device="cpu").manual_seed(int(seed))
        self.epoch, self.offset, self.batches = 0, 0, 0
        self.permutation = []
        self._new_epoch()

    def _new_epoch(self):
        self.permutation = torch.randperm(self.n, generator=self.generator).tolist()
        # torch.utils.data.RandomSampler also executes its zero-length remainder
        # randperm when n % n == 0; preserve that generator advancement exactly.
        torch.randperm(self.n, generator=self.generator)[:0]
        self.offset = 0
        self.epoch += 1

    def next_indices(self):
        if self.n - self.offset < self.batch_size:
            self.offset = self.n  # drop_last: discard the incomplete tail
            self._new_epoch()
        out = self.permutation[self.offset:self.offset + self.batch_size]
        if len(out) != self.batch_size:
            raise RuntimeError("short batch")
        self.offset += self.batch_size
        self.batches += 1
        return out

    def state_dict(self):
        return {"n": self.n, "batch_size": self.batch_size, "epoch": self.epoch,
                "permutation": self.permutation, "offset": self.offset,
                "batches": self.batches, "generator_state": self.generator.get_state()}

    def load_state_dict(self, state):
        if (int(state["n"]), int(state["batch_size"])) != (self.n, self.batch_size):
            raise ValueError("sampler shape mismatch")
        perm = list(map(int, state["permutation"]))
        if sorted(perm) != list(range(self.n)):
            raise ValueError("invalid sampler permutation")
        off = int(state["offset"])
        if not 0 <= off <= self.n:
            raise ValueError("invalid sampler offset")
        self.epoch, self.permutation, self.offset = int(state["epoch"]), perm, off
        self.batches = int(state["batches"])
        self.generator.set_state(state["generator_state"])


def group_centered_advantages(rewards, group_size=8):
    if group_size < 2 or len(rewards) % group_size:
        raise ValueError("reward vector must contain complete groups")
    values = []
    for i in range(0, len(rewards), group_size):
        group = [float(x) for x in rewards[i:i + group_size]]
        if any(x not in (0.0, 1.0) for x in group):
            raise ValueError("Task31 reward must be binary")
        mean = sum(group) / group_size
        values.extend(x - mean for x in group)
    return values


def drgrpo_loss(current_logprob, old_logprob, advantages, valid_mask,
                denominator=64 * 8 * 2048, clip_range=0.2,
                objective_mode="original", clip_ratio_c=None, log_ratio_clamp=None):
    """Clipped Dr.GRPO token objective with fixed global denominator and optional official_aligned controls."""
    if denominator <= 0 or not 0 < clip_range < 1:
        raise ValueError("invalid objective configuration")
    if objective_mode not in ("original", "official_aligned"):
        raise ValueError(f"unsupported objective_mode: {objective_mode}")
    log_ratio = current_logprob - old_logprob
    if objective_mode == "official_aligned" and log_ratio_clamp is not None:
        log_ratio = log_ratio.clamp(-float(log_ratio_clamp), float(log_ratio_clamp))
    ratio = torch.exp(log_ratio)
    clipped_ratio = ratio.clamp(1.0 - clip_range, 1.0 + clip_range)
    surrogate = torch.minimum(ratio * advantages, clipped_ratio * advantages)
    dual_clip_mask = torch.zeros_like(ratio, dtype=torch.bool)
    if objective_mode == "official_aligned" and clip_ratio_c is not None:
        c = float(clip_ratio_c)
        if c <= 1.0:
            raise ValueError("clip_ratio_c must be > 1.0")
        neg_adv = advantages < 0
        dual_surr = torch.maximum(surrogate, c * advantages)
        dual_clip_mask = neg_adv & (c * advantages > surrogate)
        surrogate = torch.where(neg_adv, dual_surr, surrogate)
    loss = -(valid_mask * surrogate).sum() / float(denominator)
    return loss, ratio.detach(), log_ratio.detach(), dual_clip_mask.detach()


def response_layout(items, pad_id, device):
    """Right-pad prefixes; construct next-token positions only for response IDs."""
    b, length = len(items), max(len(x["ids"]) for x in items)
    ids = torch.full((b, length), pad_id, dtype=torch.long, device=device)
    attention = torch.zeros_like(ids)
    positions, targets, old, adv = [], [], [], []
    for row, item in enumerate(items):
        n, prompt_len = len(item["ids"]), int(item["prompt_len"])
        comp_len = n - prompt_len
        if not 0 < prompt_len < n:
            raise ValueError("empty prompt or response")
        if comp_len != len(item["old_lp"]) or comp_len != len(item["completion_mask"]):
            raise ValueError("response/logprob/mask length mismatch")
        if any(x != 1 for x in item["completion_mask"]):
            raise ValueError("unexpected non-token completion mask")
        ids[row, :n] = torch.as_tensor(item["ids"], dtype=torch.long, device=device)
        attention[row, :n] = 1
        positions.extend(row * length + k for k in range(prompt_len - 1, n - 1))
        targets.extend(item["ids"][prompt_len:])
        old.extend(item["old_lp"])
        adv.extend([float(item["adv"])] * comp_len)
    return (ids, attention, torch.tensor(positions, dtype=torch.long, device=device),
            torch.tensor(targets, dtype=torch.long, device=device),
            torch.tensor(old, dtype=torch.float32, device=device),
            torch.tensor(adv, dtype=torch.float32, device=device))
