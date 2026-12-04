"""Strict draft waiting sends the prior commit before launching the next verify."""

import unittest
from types import SimpleNamespace

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestDecoupledStrictOverlap(CustomTestCase):
    def test_strict_mode_drains_each_verifier_result(self):
        scheduler = object.__new__(Scheduler)
        scheduler.require_mlp_sync = False
        scheduler.is_mixed_chunk = False
        for partial, previous, algorithm, expected in (
            (False, ForwardMode.EXTEND, SpeculativeAlgorithm.DECOUPLED_VERIFY, True),
            (False, ForwardMode.DECODE, SpeculativeAlgorithm.DECOUPLED_VERIFY, True),
            (True, ForwardMode.EXTEND, SpeculativeAlgorithm.DECOUPLED_VERIFY, False),
            (False, ForwardMode.EXTEND, SpeculativeAlgorithm.NONE, False),
            (False, None, SpeculativeAlgorithm.DECOUPLED_VERIFY, False),
        ):
            with self.subTest(partial=partial, previous=previous, algorithm=algorithm):
                last_batch = (
                    None
                    if previous is None
                    else SimpleNamespace(
                        forward_mode=previous,
                        spec_algorithm=algorithm,
                        grammar_needs_sync=lambda: False,
                        custom_logit_processor_needs_sync=lambda **kw: False,
                    )
                )
                with (
                    envs.SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.override(False),
                    envs.SGLANG_DECOUPLED_SPEC_ALLOW_PARTIAL.override(partial),
                ):
                    self.assertEqual(
                        scheduler.should_process_last_batch_early(last_batch), expected
                    )


if __name__ == "__main__":
    unittest.main()
