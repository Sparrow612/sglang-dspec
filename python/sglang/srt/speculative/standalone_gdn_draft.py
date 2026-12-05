"""Autoregressive standalone drafts with request-private recurrent checkpoints."""

from __future__ import annotations

from copy import copy

import torch

from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.runtime_context import get_disagg, get_spec
from sglang.srt.speculative.eagle_info import EagleDraftInput, EagleVerifyInput
from sglang.srt.speculative.eagle_worker_common import build_eagle_verify_input
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_utils import sample_draft_proposal


def _relay(bonus_tokens: torch.Tensor) -> EagleDraftInput:
    # FutureMap and the non-overlap batch filter expect the EAGLE relay shape.
    tokens = bonus_tokens.reshape(-1).to(torch.int32)
    return EagleDraftInput(
        bonus_tokens=tokens,
        topk_index=tokens[:, None].to(torch.int64),
        topk_p=torch.ones((tokens.numel(), 1), device=tokens.device),
        capture_hidden_mode=CaptureHiddenMode.NULL,
    )


class StandaloneGdnDraft:
    def __init__(self, worker):
        if worker.topk != 1:
            raise ValueError(
                "A standalone GDN draft requires a linear draft tree (topk=1)."
            )
        if worker.speculative_num_steps < 1 or get_spec().speculative_adaptive:
            raise ValueError(
                "Standalone Qwen3.5 GDN drafting requires a fixed positive draft length."
            )
        if get_disagg().disaggregation_mode != "null":
            raise ValueError(
                "Standalone Qwen3.5 GDN prefix state cannot be transferred between separate prefill and decode engines."
            )
        self.worker = worker
        self.runner = worker.draft_runner

    def _batch(self, batch):
        draft = copy(batch)
        draft.spec_algorithm = SpeculativeAlgorithm.NONE
        draft.spec_info = None
        draft.return_logprob = False
        draft.req_to_token_pool = self.runner.req_to_token_pool
        # Target cache checkpoints and copy-on-write descriptors name target slots.
        draft.mamba_track_indices = draft.mamba_track_mask = None
        draft.mamba_track_seqlens = draft.mamba_track_seqlens_cpu = None
        draft.mamba_prefill_track_mask_cpu = None
        draft.mamba_cow_src_indices = draft.mamba_cow_dst_indices = None
        draft.mamba_clear_indices = None
        return draft

    def _forward(self, draft):
        forward = ForwardBatch.init_new(
            draft,
            self.runner,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            return_hidden_states_before_norm=False,
        )
        return self.runner.forward(forward).logits_output.next_token_logits

    def prefill(self, batch, bonus_tokens):
        # Bank zero is the committed draft state just BEFORE the current bonus.
        # Feed the unshifted prompt, including its first token.
        draft = self._batch(batch)
        seats = draft.req_pool_indices
        draft.mamba_cache_src_indices = draft.mamba_cache_dst_indices = seats
        prefixes = list(batch.prefix_lens)
        lengths = list(batch.extend_lens)
        slot_ids = [req.kv.req_pool_idx for req in batch.reqs]
        for i, req in enumerate(batch.reqs):
            entry = (slot_ids[i], req.retraction_count, prefixes[i])
            if prefixes[i] and getattr(req, "_standalone_draft_prefill", None) != entry:
                # A radix hit can restore a target prefix to a new request row.
                # Reconstruct the draft's independent state from that prefix.
                lengths[i] += prefixes[i]
                prefixes[i] = 0
        fresh = [slot for slot, prefix in zip(slot_ids, prefixes) if prefix == 0]
        if fresh:
            draft.req_to_token_pool.state.pool.clear_slots(
                torch.tensor(fresh, dtype=torch.int64, device=self.runner.device)
            )
        if prefixes != batch.prefix_lens:
            ids = []
            slots = []
            offset = 0
            for i, req in enumerate(batch.reqs):
                extra = batch.prefix_lens[i] - prefixes[i]
                if extra:
                    ids.append(
                        torch.tensor(
                            req.full_untruncated_fill_ids[:extra],
                            device=self.runner.device,
                        )
                    )
                    slots.append(
                        draft.req_to_token_pool.req_to_token[slot_ids[i], :extra]
                    )
                width = batch.extend_lens[i]
                ids.append(batch.input_ids[offset : offset + width])
                slots.append(batch.out_cache_loc[offset : offset + width])
                offset += width
            draft.input_ids = torch.cat(ids)
            draft.out_cache_loc = torch.cat(slots).long()
            draft.extend_lens = lengths
            draft.prefix_lens = prefixes
            draft.extend_num_tokens = sum(lengths)
            draft.extend_logprob_start_lens = [0] * len(lengths)
        self._forward(draft)
        for i, req in enumerate(batch.reqs):
            req._standalone_draft_prefill = (
                slot_ids[i],
                req.retraction_count,
                prefixes[i] + lengths[i],
            )
        return _relay(bonus_tokens)

    def _decode(self, batch, tokens, positions, src, dst, cpu_lens):
        draft = self._batch(batch)
        draft.forward_mode = ForwardMode.DECODE
        draft.is_extend_in_batch = False
        draft.input_ids = tokens.flatten().long()
        draft.seq_lens = positions + 1
        draft.orig_seq_lens = draft.seq_lens.to(torch.int32)
        draft.seq_lens_cpu = cpu_lens
        draft.seq_lens_sum = None
        draft.max_seq_len_host = None
        draft.defer_decode_kv_binding = cpu_lens is None
        draft.out_cache_loc = draft.req_to_token_pool.req_to_token[
            draft.req_pool_indices, positions
        ].long()
        draft.mamba_cache_src_indices = src
        draft.mamba_cache_dst_indices = dst
        return self._forward(draft)

    def propose(self, batch, *, with_topology=False):
        w = self.worker
        k = w.speculative_num_steps
        if batch.forward_mode.is_idle():
            verify = EagleVerifyInput.create_idle_input(1, k, k + 1, w.device)
            return (verify, None, None) if with_topology else verify
        size = batch.batch_size()
        seats = batch.req_pool_indices
        bank_size = self.runner.req_to_token_pool.req_to_token.shape[0]
        tokens = batch.spec_info.bonus_tokens
        proposals, distributions = [], []
        sampling = batch.sampling_info
        stochastic = (
            get_spec().speculative_use_rejection_sampling
            and not sampling.facts.all_greedy
        )
        for step in range(k):
            positions = batch.seq_lens + step
            source = seats + step * bank_size
            dest = source + bank_size
            cpu_lens = (
                None if batch.seq_lens_cpu is None else batch.seq_lens_cpu + step + 1
            )
            logits = self._decode(batch, tokens, positions, source, dest, cpu_lens)
            if stochastic:
                probs, _, tokens = sample_draft_proposal(
                    logits,
                    sampling.temperatures,
                    sampling.top_ks,
                    sampling_seeds=sampling.sampling_seeds,
                    positions=positions,
                    draft_step=step,
                )
                distributions.append(probs)
            else:
                tokens = logits.argmax(dim=-1)
            proposals.append(tokens.flatten())
        draft_tokens = torch.stack(proposals, dim=1)
        parents = w._topk1_parents_prealloc[:size]
        indices = w._topk1_score_indices_prealloc[:size]
        verify = build_eagle_verify_input(
            batch,
            batch.spec_info,
            parents,
            indices,
            draft_tokens,
            torch.stack(distributions, dim=1) if distributions else None,
            target_worker=w.target_worker,
            topk=1,
            num_steps=k,
            num_draft_tokens=k + 1,
            tree_mask_mode=w.tree_mask_mode,
            device=w.device,
        )
        return (verify, parents, indices) if with_topology else verify

    def commit(self, batch, result):
        # Verify input columns hold [previous bonus, proposal 1, ..., proposal K].
        # The last accepted input precedes the NEW bonus. Re-run just this token
        # from the corresponding bank and publish its state to bank zero.
        if not batch.forward_mode.is_idle():
            last = result.accept_lens.long() - 1
            seats = batch.req_pool_indices
            inputs = batch.spec_info.draft_token.view(seats.numel(), -1)
            tokens = inputs.gather(1, last[:, None]).flatten()
            positions = result.new_seq_lens - 1
            bank_size = self.runner.req_to_token_pool.req_to_token.shape[0]
            cpu_lens = (
                result.new_seq_lens.cpu()
                if self.runner.attn_backend.needs_cpu_seq_lens
                else None
            )
            self._decode(
                batch, tokens, positions, seats + last * bank_size, seats, cpu_lens
            )
        result.next_draft_input = _relay(result.next_draft_input.bonus_tokens)
