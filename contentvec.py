"""Inference for the bundled ContentVec 500 encoder (HuBERT base, no masking).

Only the v2 / 768-channel path is needed. No hub client or network fallback.
"""
import torch
from torch.nn import functional as F


class ContentVec:
    def __init__(self, path, device):
        w = torch.load(path, map_location="cpu", weights_only=True)
        prefix = "encoder.pos_conv_embed.conv."
        v = w.pop(prefix+"weight_v")
        w[prefix+"weight"] = v * (w.pop(prefix+"weight_g") / v.norm(dim=(0, 1), keepdim=True))
        self.weights = {k: v.to(device) for k, v in w.items()}

    @torch.no_grad()
    def __call__(self, samples):
        w = self.weights

        def params(name):
            return w[name+".weight"], w[name+".bias"]

        def norm(x, name):
            return F.layer_norm(x, (x.shape[-1],), *params(name))

        x = samples[:, None, :]
        for i, stride in enumerate((5, 2, 2, 2, 2, 2, 2)):
            key = f"feature_extractor.conv_layers.{i}"
            x = F.conv1d(x, w[key+".conv.weight"], stride=stride)
            if i == 0:
                x = F.group_norm(x, 512, *params(key+".layer_norm"))
            x = F.gelu(x)
        x = norm(x.transpose(1, 2), "feature_projection.layer_norm")
        x = F.linear(x, *params("feature_projection.projection"))
        pos = F.conv1d(x.transpose(1, 2), *params("encoder.pos_conv_embed.conv"),
                       padding=64, groups=16)[:, :, :-1]
        x = norm(x + F.gelu(pos).transpose(1, 2), "encoder.layer_norm")
        b, n, d = x.shape
        for i in range(12):
            key = f"encoder.layers.{i}."
            qkv = [F.linear(x, *params(key+"attention."+s+"_proj")).view(b, n, 12, 64)
                   .transpose(1, 2) for s in "qkv"]
            attn = F.scaled_dot_product_attention(*qkv).transpose(1, 2).reshape(b, n, d)
            x = norm(x + F.linear(attn, *params(key+"attention.out_proj")), key+"layer_norm")
            y = F.gelu(F.linear(x, *params(key+"feed_forward.intermediate_dense")))
            x = norm(x + F.linear(y, *params(key+"feed_forward.output_dense")), key+"final_layer_norm")
        return x
