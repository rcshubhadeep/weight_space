"""LLML lab 01. Compile a token-state program into a fixed ReLU recurrent cell.

Run from the repository root with python -m examples.llml_state_lab.
Input columns follow Program.tokens. Each entry in a rule names the next state.
"""
from dataclasses import dataclass
from itertools import product

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Program:
    tokens: tuple[str, ...]
    rules: dict[str, tuple[str, ...]]
    start: str
    accepting: set[str]


# Three token classes for a controlled text stream. QUOTE toggles quotation.
MENTION = Program(
    tokens=("QUOTE", "ALERT", "OTHER"),
    rules={
        "outside": ("inside", "found", "outside"),
        "inside": ("outside", "inside", "inside"),
        "found": ("found", "found", "found"),
    },
    start="outside",
    accepting={"found"},
)

BEACON = Program(
    tokens=("pulse", "idle"),
    rules={"dark": ("lit", "dark"), "lit": ("dark", "lit")},
    start="dark",
    accepting={"lit"},
)


class CompiledCell(nn.Module):
    def __init__(self, spec):
        super().__init__()
        states = list(spec.rules)
        n, m = len(states), len(spec.tokens)
        if n == 0 or m == 0 or len(set(spec.tokens)) != m:
            raise ValueError("Expected states and a nonempty alphabet of distinct tokens")
        if spec.start not in states or not spec.accepting.issubset(states):
            raise ValueError("Unknown initial or accepting state")
        gates = torch.zeros(n*m, n+m)
        destinations = torch.zeros(n, n*m)
        for s, state in enumerate(states):
            row = spec.rules[state]
            if len(row) != m or any(target not in states for target in row):
                raise ValueError(f"Incomplete or invalid rule for {state}")
            for t, target in enumerate(row):
                k = s*m+t
                gates[k,s] = gates[k,n+t] = 1
                destinations[states.index(target),k] = 1
        self.register_buffer("gates", gates)
        self.register_buffer("destinations", destinations)
        self.register_buffer("initial", torch.eye(n)[states.index(spec.start)])
        self.register_buffer("readout", torch.tensor([float(s in spec.accepting) for s in states]))
        self.register_buffer("alphabet", torch.eye(m))

    def step(self, state, token):
        inputs = torch.cat([state, self.alphabet[token]], dim=-1)
        active = F.relu(F.linear(inputs, self.gates) - 1)
        return F.linear(active, self.destinations)

    def forward(self, token_ids):
        state = self.initial.expand(token_ids.shape[0], -1)
        for token in token_ids.unbind(1):
            state = self.step(state, token)
        return (state @ self.readout).bool()


def interpret(spec, stream):
    state = spec.start
    for t in stream:
        state = spec.rules[state][t]
    return state in spec.accepting


@torch.inference_mode()
def lab(spec, device):
    net = CompiledCell(spec).to(device)
    checked = 0
    for length in range(9):
        streams = list(product(range(len(spec.tokens)), repeat=length))
        ids = torch.tensor(streams, dtype=torch.long, device=device)
        if net(ids).tolist() != [interpret(spec, s) for s in streams]:
            raise AssertionError(f"Disagreement at length {length}")
        checked += len(streams)
    long_streams = torch.randint(len(spec.tokens), (16,1024),
                                 generator=torch.Generator().manual_seed(32))
    # Delay the first informative event until near the end in half the cases.
    long_streams[:8,:1000] = len(spec.tokens)-1
    assert net(long_streams.to(device)).tolist() == [interpret(spec,s) for s in long_streams.tolist()]
    return checked, len(long_streams)


if __name__=="__main__":
    for name,spec in (("beacon", BEACON), ("unquoted alert", MENTION)):
        short,long = lab(spec,"cuda")
        print(f"{name}: {short} exhaustive streams through length 8 and {long} length-1024 streams matched")
