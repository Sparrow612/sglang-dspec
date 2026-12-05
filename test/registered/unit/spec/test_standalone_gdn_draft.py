"""State ownership across independent GDN draft rounds."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.standalone_gdn_draft import StandaloneGdnDraft
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def advance(state, token):
    return (state * 13 + token + 1) % 127


def reference(tokens):
    state = 0
    for token in tokens:
        state = advance(state, token)
    return state


class TinyRecurrentRunner:
    """A single-token recurrence with one distinct next-token argmax per state."""

    device = "cpu"
    attn_backend = SimpleNamespace(needs_cpu_seq_lens=False)

    def __init__(self):
        self.states = torch.full((12,), 37, dtype=torch.long)
        self.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(48).view(3, 16),
            state=SimpleNamespace(pool=self),
        )

    def clear_slots(self, slots):
        self.states[slots] = 0

    def forward(self, fb):
        groups = (
            fb.input_ids.split(fb.extend_lens)
            if fb.forward_mode.is_extend()
            else fb.input_ids.split(1)
        )
        logits = torch.zeros((len(groups), 127))
        for i, tokens in enumerate(groups):
            state = int(self.states[fb.mamba_cache_src_indices[i]])
            for token in tokens.tolist():
                state = advance(state, token)
            self.states[fb.mamba_cache_dst_indices[i]] = state
            logits[i, state] = 1
        return SimpleNamespace(logits_output=SimpleNamespace(next_token_logits=logits))


class TestStandaloneGdnDraft(CustomTestCase):
    def setUp(self):
        self.enterContext(get_context().override_server_args())
        self.runner = TinyRecurrentRunner()
        self.draft = StandaloneGdnDraft(
            SimpleNamespace(
                topk=1,
                device="cpu",
                speculative_num_steps=3,
                draft_runner=self.runner,
                _topk1_parents_prealloc=torch.tensor([[-1, 0, 1]]).repeat(2, 1),
                _topk1_score_indices_prealloc=torch.tensor([[0, 1, 2]]).repeat(2, 1),
                target_worker=None,
                tree_mask_mode=None,
            )
        )
        self.enterContext(
            patch(
                "sglang.srt.speculative.standalone_gdn_draft.ForwardBatch.init_new",
                side_effect=lambda batch, *args, **kwargs: batch,
            )
        )
        self.enterContext(
            patch(
                "sglang.srt.speculative.standalone_gdn_draft.build_eagle_verify_input",
                side_effect=lambda batch, relay, parents, indices, tokens, *args, **kw: (
                    SimpleNamespace(
                        draft_token=torch.cat(
                            [relay.bonus_tokens[:, None], tokens], dim=1
                        )
                    )
                ),
            )
        )

    def batch(self, prompts, prefixes):
        reqs = [
            SimpleNamespace(
                kv=SimpleNamespace(req_pool_idx=i + 1),
                retraction_count=0,
                full_untruncated_fill_ids=tokens,
            )
            for i, tokens in enumerate(prompts)
        ]
        lengths = [len(tokens) - prefix for tokens, prefix in zip(prompts, prefixes)]
        return SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            reqs=reqs,
            req_pool_indices=torch.arange(1, len(reqs) + 1),
            prefix_lens=prefixes,
            extend_lens=lengths,
            input_ids=torch.tensor(
                [t for row, n in zip(prompts, prefixes) for t in row[n:]]
            ),
            out_cache_loc=torch.arange(sum(lengths)),
            seq_lens=torch.tensor([len(row) for row in prompts]),
            seq_lens_cpu=None,
            batch_size=lambda: len(reqs),
            sampling_info=SimpleNamespace(facts=SimpleNamespace(all_greedy=True)),
        )

    def test_reused_rows_and_cached_or_chunked_prefix(self):
        prefix = [31, 12, 96]
        suffix = [32, 14]
        batch = self.batch([prefix], [0])
        self.draft.prefill(batch, torch.tensor([7]))
        self.assertEqual(int(self.runner.states[1]), reference(prefix))
        # The same request continues its previous chunk.
        batch.reqs[0].full_untruncated_fill_ids = prefix + suffix
        batch.input_ids = torch.tensor(suffix)
        batch.prefix_lens = [len(prefix)]
        batch.extend_lens = [len(suffix)]
        self.draft.prefill(batch, torch.tensor([5]))
        self.assertEqual(int(self.runner.states[1]), reference(prefix + suffix))
        # A different request receives the same row, with a target radix hit.
        new = [1, 29, 11, 8, 17]
        self.draft.prefill(self.batch([new], [3]), torch.tensor([42]))
        self.assertEqual(int(self.runner.states[1]), reference(new))

    def test_rollback_advances_only_the_accepted_prefix_for_each_row(self):
        prompts = [[2, 17, 9], [28, 6]]
        old_bonus = torch.tensor([11, 13])
        batch = self.batch(prompts, [0, 0])
        batch.spec_info = self.draft.prefill(batch, old_bonus)
        batch.forward_mode = ForwardMode.DECODE
        verify = self.draft.propose(batch)
        expected_windows = []
        for prompt, bonus in zip(prompts, old_bonus.tolist()):
            window = [bonus]
            for _ in range(3):
                window.append(reference(prompt + window))
            expected_windows.append(window)
        self.assertEqual(verify.draft_token.tolist(), expected_windows)
        self.assertEqual(
            self.runner.states[1:3].tolist(), [reference(p) for p in prompts]
        )
        # Reject the first proposal on row 1, but accept the full chain on row 2.
        accepted = torch.tensor([1, 4])
        new_bonus = torch.tensor([5, 12])
        result = SimpleNamespace(
            accept_lens=accepted,
            new_seq_lens=batch.seq_lens + accepted,
            next_draft_input=SimpleNamespace(bonus_tokens=new_bonus),
        )
        batch.spec_info = verify
        batch.forward_mode = ForwardMode.TARGET_VERIFY
        self.draft.commit(batch, result)
        histories = [
            prompt + window[:n]
            for prompt, window, n in zip(prompts, expected_windows, accepted.tolist())
        ]
        self.assertEqual(
            self.runner.states[1:3].tolist(), [reference(p) for p in histories]
        )
        batch.spec_info = result.next_draft_input
        batch.forward_mode = ForwardMode.DECODE
        batch.seq_lens = result.new_seq_lens
        next_window = self.draft.propose(batch).draft_token
        self.assertEqual(
            next_window[:, 1].tolist(),
            [
                reference(history + [bonus])
                for history, bonus in zip(histories, new_bonus.tolist())
            ],
        )


if __name__ == "__main__":
    unittest.main()
