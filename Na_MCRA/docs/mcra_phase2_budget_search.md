# MCRA Phase 2 budget search

Phase 1 remains the default control path: the actor receives the environment's
current budget and outputs the usual 12 joint-position targets. Phase 2 is an
opt-in inference mode that searches the budget coordinate without changing the
robot, action, PD, or MCRA state interfaces.

## Search rule

For a fixed observation, the helper evaluates the budget-augmented critic input
`o_z` and computes

`F(z) = max(V_cost(o_z) - z, V_reach(o_z) + delta)`.

If the lower endpoint is already feasible, it is returned. If the upper endpoint
is not feasible, the result returns the upper endpoint with `infeasible=true`.
Otherwise, batched bisection contracts an infeasible/feasible bracket and returns
the conservative feasible upper bound. This makes missing brackets explicit
instead of silently producing a false `z*`.

The inference script supports:

```text
--budget_mode=fixed       # default, Phase 1 behavior
--budget_mode=search      # Phase 2 diagnostic/inference mode
--budget_search_period=10 # search every 10 low-level steps (5 Hz at 50 Hz control)
```

Searches are batched and run under `torch.inference_mode()`. The selected budget
is injected into both actor and critic observations; physical `env.mcra_budget`
is not rewritten by the search. Therefore search mode is an evaluation/low-
frequency policy-selection aid, while the fixed mode remains the deployment
default unless a longer training run validates the searched policy.

## Verification

The CPU toy test with 8 bisection iterations recovered a cost boundary of 0.35
within 0.004 and explicitly identified an infeasible upper bracket. A synthetic
batch of 4096 critic observations (701 dimensions, 8 iterations) took 15.28 ms
per search on CPU and allocated only 2.6 kB of Python-tracked memory.

The real IsaacLab smoke evaluation used a deterministic MCRA checkpoint, two
environments, 12 control steps, and `period=10`:

```text
budget_mode=search
budget_search_calls=2
budget_search_feasible_mean=0
budget_search_infeasible_mean=1
budget_search_latency_ms_mean=27.74
throughput=42.02 env-steps/s
done_rate=0
```

The short smoke checkpoint has no feasible value bracket, so it correctly falls
back to the upper endpoint. The measured search call is longer than one 20 ms
50 Hz control period; consequently online search is not enabled by default.
The fixed-budget path remains the real-time path, and Phase 2 should be used
offline or at a lower supervisory frequency until a fully trained checkpoint
and an asynchronous deployment integration are available.
