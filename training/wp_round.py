"""The conversation word model with its weights rounded per row to 8 and 4 bits, scored on taps."""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wp_eval import evaluate, V
import torch.nn as nn
E, H, N = 96, 256, V + 2
class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb = nn.Embedding(N, E); s.rnn = nn.LSTM(E, H, batch_first=True)
        s.proj = nn.Linear(H, E); s.bias = nn.Parameter(torch.zeros(N))
    def forward(s, x):
        h, _ = s.rnn(s.emb(x)); return s.proj(h) @ s.emb.weight.T + s.bias
sd = torch.load(os.environ["WP_DIR"] + "/lstm_96_256.pt", map_location="cpu")
def round_rows(t, bits):
    q = 2 ** (bits - 1) - 1
    s = t.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / q
    return (t / s).round().clamp(-q, q) * s
for bits in (8, 4):
    net = Net()
    net.load_state_dict({k: round_rows(v, bits) if v.dim() == 2 else v for k, v in sd.items()})
    net.eval()
    nw = sum(v.numel() for v in sd.values() if v.dim() == 2)
    @torch.no_grad()
    def scores(ctx):
        return torch.softmax(net(torch.tensor([ctx[-20:]]))[0, -1], -1).numpy()
    print(f"{bits}-bit: {nw * bits / 8 / 1e6:.2f} MB of weights", flush=True)
    evaluate(scores, f"model {bits}-bit", every=300)
