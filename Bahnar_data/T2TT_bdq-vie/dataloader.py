import math
import random
from typing import List, Iterable, Optional
import torch
from torch.utils.data import DataLoader
from torch.utils.data.sampler import BatchSampler
import torch.distributed as dist
from trl import SFTTrainer


class DynamicBatchSampler(BatchSampler):
    """
    Dynamic batching theo token với hai chế độ:

    mode="bucket" — gom các sample cùng file (source_id) vào cùng bucket,
                    shuffle trong bucket, rồi pack theo max_tokens.
    mode="random" — trộn ngẫu nhiên toàn bộ dataset, pack theo max_tokens.
    """

    MODES = ("bucket", "random")

    def __init__(
        self,
        lengths: List[int],
        max_tokens: int,
        batch_size_limit: int,
        mode: str = "random",
        source_ids: Optional[List[int]] = None,  # bắt buộc khi mode="bucket"
        batch_size_multiple: int = 8,
        seed: int = 42,
        distributed: bool = False,
    ):
        assert mode in self.MODES, f"mode phải là một trong {self.MODES}, nhận: {mode!r}"
        if mode == "bucket" and source_ids is None:
            raise ValueError("mode='bucket' yêu cầu truyền source_ids.")

        self.lengths = list(lengths)
        self.max_tokens = max_tokens
        self.batch_size_limit = batch_size_limit
        self.mode = mode
        self.source_ids = list(source_ids) if source_ids is not None else None
        self.batch_size_multiple = batch_size_multiple
        self.seed = seed
        self.distributed = distributed

        self._batches = self._make_batches()

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _pack(self, idxs: List[int], rng: random.Random, batches: List[List[int]]):
        """Greedy pack một danh sách indices vào batches theo max_tokens."""
        current_batch: List[int] = []
        current_max_len = 0

        for i in idxs:
            sample_len = self.lengths[i]
            next_len = max(current_max_len, sample_len)
            next_size = len(current_batch) + 1

            if (next_size * next_len > self.max_tokens or next_size > self.batch_size_limit) \
                    and current_batch:
                self._flush(current_batch, i, batches)
                current_batch = [i]
                current_max_len = sample_len
            else:
                current_batch.append(i)
                current_max_len = next_len

        if current_batch:
            batches.append(current_batch)

    def _flush(self, batch: List[int], overflow_idx: int, batches: List[List[int]]):
        """Chốt batch, ép bội số 8 nếu cần, trả leftover về caller qua mutation."""
        remainder = len(batch) % 8
        if remainder != 0 and len(batch) > 8:
            cut = len(batch) - remainder
            batches.append(batch[:cut])
            # leftover được caller xử lý — ta mutate in-place
            del batch[cut:]
            # đưa leftover trở lại để _pack tái sử dụng — không thể trực tiếp,
            # nên caller (_pack) phải nhận lại; ta dùng cách đơn giản hơn dưới.
        else:
            batches.append(list(batch))
            batch.clear()

    # ------------------------------------------------------------------

    def _make_batches(self) -> List[List[int]]:
        rng = random.Random(self.seed)
        batches: List[List[int]] = []

        if self.mode == "random":
            idxs = list(range(len(self.lengths)))
            rng.shuffle(idxs)
            self._pack_greedy(idxs, batches)

        else:  # "bucket"
            # gom theo source_id
            buckets: dict = {}
            for idx, sid in enumerate(self.source_ids):
                buckets.setdefault(sid, []).append(idx)

            for sid in sorted(buckets):
                idxs = buckets[sid]
                rng.shuffle(idxs)
                self._pack_greedy(idxs, batches)

        rng.shuffle(batches)
        return batches

    def _pack_greedy(self, idxs: List[int], batches: List[List[int]]):
        """Greedy token-packing với xử lý leftover bội số 8."""
        current_batch: List[int] = []
        current_max_len = 0

        for i in idxs:
            sample_len = self.lengths[i]
            next_len = max(current_max_len, sample_len)
            next_size = len(current_batch) + 1

            over_token = next_size * next_len > self.max_tokens
            over_count = next_size > self.batch_size_limit

            if (over_token or over_count) and current_batch:
                m = self.batch_size_multiple
                remainder = len(current_batch) % m
                if remainder != 0 and len(current_batch) > m:
                    cut = len(current_batch) - remainder
                    batches.append(current_batch[:cut])
                    leftover = current_batch[cut:]
                    current_batch = leftover + [i]
                    current_max_len = max(self.lengths[j] for j in current_batch)
                else:
                    batches.append(current_batch)
                    current_batch = [i]
                    current_max_len = sample_len
            else:
                current_batch.append(i)
                current_max_len = next_len

        if current_batch:
            batches.append(current_batch)

    # ------------------------------------------------------------------

    def __iter__(self) -> Iterable[List[int]]:
        if self.distributed and dist.is_available() and dist.is_initialized():
            world_size = dist.get_world_size()
            rank = dist.get_rank()
            for i, batch in enumerate(self._batches):
                if i % world_size == rank:
                    yield batch
        else:
            yield from self._batches

    def __len__(self) -> int:
        if self.distributed and dist.is_available() and dist.is_initialized():
            return math.ceil(len(self._batches) / dist.get_world_size())
        return len(self._batches)


# ---------------------------------------------------------------------------

class DynamicSFTTrainer(SFTTrainer):
    """
    SFTTrainer với DynamicBatchSampler.

    mode="random"  — trộn ngẫu nhiên toàn bộ, pack theo max_tokens (mặc định)
    mode="bucket"  — bucket theo file (source_id), pack theo max_tokens
    """

    def __init__(
        self,
        max_tokens_per_batch: int = 20480,
        mode: str = "random",
        batch_size_multiple: int = 8,
        dataloader_num_workers: int = 8,
        dataloader_prefetch_factor: int = 4,
        dataloader_pin_memory: bool = True,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.max_tokens_per_batch = max_tokens_per_batch
        assert mode in DynamicBatchSampler.MODES, \
            f"mode phải là một trong {DynamicBatchSampler.MODES}, nhận: {mode!r}"
        self.mode = mode
        self.batch_size_multiple = batch_size_multiple
        self.dataloader_num_workers = dataloader_num_workers
        self.dataloader_prefetch_factor = dataloader_prefetch_factor
        self.dataloader_pin_memory = dataloader_pin_memory

    def get_train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        if not hasattr(self.train_dataset, "lengths"):
            print("⚠️  Dataset thiếu lengths. Fallback default sampler.")
            return super().get_train_dataloader()

        lengths = self.train_dataset.lengths
        max_tokens = self.max_tokens_per_batch
        batch_size_limit = self.args.train_batch_size
        distributed = torch.distributed.is_available() and torch.distributed.is_initialized()

        source_ids = None
        effective_mode = self.mode
        if self.mode == "bucket":
            if not hasattr(self.train_dataset, "source_ids"):
                print("⚠️  mode='bucket' nhưng dataset thiếu source_ids. Fallback mode='random'.")
                effective_mode = "random"
            else:
                source_ids = self.train_dataset.source_ids

        print(f"Dynamic Batching [mode={effective_mode}]: max_tokens={max_tokens}, batch_size_limit={batch_size_limit}, batch_size_multiple={self.batch_size_multiple}")

        batch_sampler = DynamicBatchSampler(
            lengths=lengths,
            max_tokens=max_tokens,
            batch_size_limit=batch_size_limit,
            mode=effective_mode,
            source_ids=source_ids,
            batch_size_multiple=self.batch_size_multiple,
            seed=self.args.seed,
            distributed=distributed,
        )

        num_workers = self.dataloader_num_workers
        pin_memory = self.dataloader_pin_memory
        prefetch_factor = self.dataloader_prefetch_factor

        dataloader_kwargs = {
            "batch_sampler": batch_sampler,
            "collate_fn": self.data_collator,
            "num_workers": num_workers,
            "pin_memory": pin_memory,
        }
        if prefetch_factor is not None and num_workers > 0:
            dataloader_kwargs["prefetch_factor"] = prefetch_factor

        return DataLoader(
            self.train_dataset,
            **dataloader_kwargs,
        )
