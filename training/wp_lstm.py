"""A word-level next-word model: word table (tied with the output), an LSTM and a projection.
python wp_lstm.py EMB HIDDEN MINUTES OUT"""
import math, os, sys, time, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wp_eval import D, V, BOS, UNK, ids, evaluate
E, H, MIN, OUT = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
MAX_STEPS = int(sys.argv[5]) if len(sys.argv) > 5 else 10 ** 9
N = V + 2
dev = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0)

class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb = nn.Embedding(N, E); s.rnn = nn.LSTM(E, H, batch_first=True)
        s.proj = nn.Linear(H, E); s.bias = nn.Parameter(torch.zeros(N))
    def forward(s, x, state=None):
        h, state = s.rnn(s.emb(x), state)
        return s.proj(h) @ s.emb.weight.T + s.bias, state

net = Net().to(dev)
print(f"{sum(p.numel() for p in net.parameters())/1e6:.2f}M parameters on {dev}", flush=True)
seq = []
for l in open(f"{D}/train.txt"):
    seq.append(BOS); seq.extend(ids(l.split()))
a = torch.tensor(seq)
val, tr = a[:50000], a[50000:]
T, B = 32, 256
opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.01)
t0, step = time.time(), 0
def val_loss():
    net.eval()
    with torch.no_grad():
        x = val[: (len(val) - 1) // T * T]
        xs, ys = x.view(-1, T), val[1: len(x) + 1].view(-1, T)
        tot = 0.0
        for k in range(0, len(xs), 64):
            lg, _ = net(xs[k:k + 64].to(dev))
            tot += nn.functional.cross_entropy(lg.reshape(-1, N), ys[k:k + 64].reshape(-1).to(dev), reduction="sum").item()
        l = tot / ys.numel()
    net.train(); return l
# Until it stops improving: check every 500 steps; halve the rate when a check doesn't beat the
# best, stop after 3 such checks in a row, keep the best. MIN is only a safety cap.
import copy
lr, best, best_state, bad = 3e-3, float("inf"), None, 0
while time.time() - t0 < MIN * 60 and step < MAX_STEPS:
    i = torch.randint(0, len(tr) - T - 1, (B,))
    x = torch.stack([tr[j:j + T] for j in i]).to(dev)
    y = torch.stack([tr[j + 1:j + T + 1] for j in i]).to(dev)
    for g in opt.param_groups: g["lr"] = lr * min(1, step / 200)
    lg, _ = net(x)
    loss = nn.functional.cross_entropy(lg.reshape(-1, N), y.reshape(-1))
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    step += 1
    if step % 500 == 0:
        vl = val_loss()
        if vl < best - 1e-3:
            best, best_state, bad = vl, copy.deepcopy(net.state_dict()), 0
            torch.save(best_state, OUT)   # the best so far, so stopping early loses nothing
        else:
            bad += 1; lr /= 2
        print(f"step {step}: held-out {vl:.3f} (perplexity {math.exp(vl):.0f}){'' if bad == 0 else f', no better ({bad}), rate now {lr:.1e}'}, "
              f"{(time.time()-t0)/60:.1f} min, {step*B*T/1e6:.0f}M words seen", flush=True)
        if bad == 3:
            print("stopped: 3 checks without improving", flush=True); break
net.load_state_dict(best_state)
torch.save(net.state_dict(), OUT)
net.eval().cpu()
@torch.no_grad()
def scores(ctx):
    lg, _ = net(torch.tensor([ctx[-20:]]))
    return lg[0, -1].numpy()
evaluate(scores, f"LSTM {E}/{H}")
