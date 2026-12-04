"""Load the verified NC-016 round-two inference adapter."""

import hashlib


ADAPTER_SHA256 = "1dcbca513ac63f44499ed31b375f61753904515f4ef2def82c4a1948ce7f1c28"
RANK = 8
ALPHA = 16
LAST_LAYERS = 8
PROJECTIONS = ("q_proj", "v_proj")


def load_verified_adapter(model, path):
    torch = model.torch
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != ADAPTER_SHA256:
            raise ValueError("NC-016 round-two LoRA checkpoint digest mismatch")
        stream.seek(0)
        factors = torch.load(stream, map_location="cpu", weights_only=True)

    class Projection(torch.nn.Module):
        def __init__(self, base, down, up):
            super().__init__()
            self.base = base
            self.register_buffer("down", down.to(device=base.weight.device, dtype=torch.float32))
            self.register_buffer("up", up.to(device=base.weight.device, dtype=torch.float32))

        def forward(self, x):
            linear = torch.nn.functional.linear
            delta = linear(linear(x.float(), self.down), self.up)
            return self.base(x) + (delta * (ALPHA / RANK)).to(x.dtype)

    llm = model.model.llm
    layers = llm.model.layers
    if len(layers) < LAST_LAYERS:
        raise ValueError("NC-016 LoRA requires at least eight language layers")
    targets = {
        f"{index}.{name}": (layers[index].self_attn, name)
        for index in range(len(layers) - LAST_LAYERS, len(layers))
        for name in PROJECTIONS
    }
    if factors.keys() != targets.keys():
        raise ValueError("NC-016 LoRA projections do not match the loaded model")
    for key, (attention, name) in targets.items():
        base = getattr(attention, name)
        down, up = (factors[key][factor] for factor in ("down", "up"))
        if (down.shape != (RANK, base.in_features) or up.shape != (base.out_features, RANK)
                or not torch.isfinite(down).all() or not torch.isfinite(up).all()):
            raise ValueError(f"invalid NC-016 LoRA factors for {key}")
        setattr(attention, name, Projection(base, down, up))
    llm.config.use_cache = False
    return {"path": str(path), "sha256": ADAPTER_SHA256, "rank": RANK, "alpha": ALPHA,
            "last_layers": LAST_LAYERS, "projections": PROJECTIONS}
