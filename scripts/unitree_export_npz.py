"""Export Unitree's TorchScript G1 policy (LSTM 47->64, actor 64->32 ELU ->12) to .npz; also the torch reference for the
parity check: `unitree_export_npz.py --ref obs.npz out.npz` runs the TorchScript module on recorded obs sequences.
Runs in third_party/.venv-torch only (torch is not a host dependency)."""
import sys

import numpy as np
import torch


def load(p):
    m = torch.jit.load(p)
    m.eval()
    return m


def export(src, dst):
    m = load(src)
    P = {k: v.detach().numpy().astype(np.float64) for k, v in m.named_parameters()}
    assert getattr(m.actor, "1").original_name == "ELU" and m.memory.original_name == "LSTM"
    np.savez(dst, w_ih=P["memory.weight_ih_l0"], w_hh=P["memory.weight_hh_l0"], b_ih=P["memory.bias_ih_l0"],
             b_hh=P["memory.bias_hh_l0"], a0_w=P["actor.0.weight"], a0_b=P["actor.0.bias"],
             a2_w=P["actor.2.weight"], a2_b=P["actor.2.bias"])
    print("exported", dst, {k: v.shape for k, v in P.items()})


def reference(src, obs_npz, dst):
    d = np.load(obs_npz)
    out = {}
    for k in d.files:                                  # each: (T, 47) one episode; fresh LSTM state per sequence
        m = load(src)
        with torch.no_grad():
            out[k] = np.stack([m(torch.tensor(o, dtype=torch.float32)[None]).numpy()[0] for o in d[k]])
    np.savez(dst, **out)
    print("reference", dst, {k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    if sys.argv[1] == "--ref":
        reference(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        export(sys.argv[1], sys.argv[2])
