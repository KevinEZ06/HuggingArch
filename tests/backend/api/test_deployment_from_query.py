"""The deployment a GET endpoint's query describes.

`/inference/compute-graph` and `/fusion/fired` answer what a framework claims
for a deployment, and a framework's dispatch reads a server option's VALUE:
vLLM's `moe_backend` picks between three MoE kernels and `linear_backend`
between two GEMMs (`framework_bindings/vllm.yaml`), each declared as
`server_flag: {name, default, value}`. These endpoints took a comma-separated
`framework_flags` instead, which could only ever say that a flag is on — so a
deployment the estimate priced with `moe_backend=deep_gemm` could not be
stated on the query at all, and the graph was drawn (and the fire report
written) for the framework's defaults while the caller believed it had said
otherwise.

`framework_options` is now the estimate body's own field, as JSON text — the
way `precision` already travels on a query — so both routes speak one
vocabulary and `deployment_from_query` is its one parse.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.api._models import deployment_from_query


class TestDeploymentFromQuery(unittest.TestCase):
    def test_a_server_option_keeps_its_value(self):
        """The whole point: a named kernel, not a boolean. `deep_gemm` has to
        arrive as `deep_gemm`, because the binding entry holds while the
        option IS that value — `True` matches no entry at all."""
        deployment = deployment_from_query(
            '{"moe_backend": "deep_gemm", "enable_fused_qk_norm_rope": true,'
            ' "kv_split": 4}', None)
        self.assertEqual(deployment.flag("moe_backend", None), "deep_gemm")
        self.assertIs(deployment.flag("enable_fused_qk_norm_rope", None), True)
        self.assertEqual(deployment.flag("kv_split", None), 4)
        # An option nobody set stays the framework's own default.
        self.assertIsNone(deployment.flag("linear_backend", None))

    def test_no_options_is_the_frameworks_defaults(self):
        for text in (None, ""):
            with self.subTest(framework_options=text):
                self.assertEqual(
                    deployment_from_query(text, None).server_flags, ())

    def test_the_activation_dtype_rides_along(self):
        """The other half of the deployment a `when:` reads."""
        # Canonicalised by the deployment, as the estimate's dtype is.
        self.assertEqual(
            deployment_from_query(None, "bfloat16").activation_dtype, "BF16")

    def test_what_is_not_a_server_option_is_refused(self):
        """Refused by name rather than dropped: an option that does not
        arrive is an option the dispatch answers at its default, which is a
        different deployment from the one asked about."""
        for text in ('[1, 2]', '"moe_backend"', '{', '{"moe_backend": [1]}',
                     '{"moe_backend": {"name": "deep_gemm"}}'):
            with (self.subTest(framework_options=text),
                  self.assertRaises(ValueError)):
                deployment_from_query(text, None)


if __name__ == "__main__":
    unittest.main()
