"""Run from the repository root with python -m website.export."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from examples.weights_only_sms import OUT, features, network, split, written_network

torch.set_num_threads(1)
train, test, _ = split()
report = json.loads((OUT / "report.json").read_text())
for name, rows in [("train", train), ("test", test)]:
    assert [hashlib.sha256(r["text"].encode()).hexdigest() for r in rows] == report[name+"_ids"]
enc = np.load(OUT / "encoder.npz")


def project(rows):
    return torch.from_numpy((features(rows) - enc["center"]) @ enc["projection"])


x = project(train).round(decimals=2)
y = torch.tensor([int(r["label"] == "spam") for r in train])
torch.manual_seed(0)
fit = network()
opt = torch.optim.AdamW(fit.parameters(), lr=.025, weight_decay=.05)
for _ in range(150):
    loss = torch.nn.functional.cross_entropy(fit(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()

messages = ["Congratulations! You've won a free holiday. Call now to claim your prize!",
            "Are we still meeting at noon?", "FREE entry! Text WIN to 80085 now!",
            "I'll be home in 10 minutes.", "Straße ☀", "", "Can you pick up some milk?"]
xt = project(test)
writer = written_network()
for name, model in [("writer", writer), ("fitted_0", fit)]:
    assert model(xt).argmax(1).tolist() == report["predictions"][name]
reference = writer(project([{"text": m} for m in messages])).tolist()
print(json.dumps(list(zip(messages, reference))))
sms = json.loads(Path("results/sms_controls/report.json").read_text())
ag = json.loads(Path("results/library_milestone/ag_news/report.json").read_text())
data = dict(center=enc["center"].tolist(), projection=enc["projection"].tolist(),
            writer=json.loads((OUT / "writer.json").read_text()),
            fitted={k:v.tolist() for k,v in fit.state_dict().items()},
            fold={chr(i):chr(i).casefold() for i in range(0x110000)
                  if chr(i).lower()!=chr(i).casefold()},
            messages=messages, reference=reference, vectors=xt.tolist(), labels=report["gold"],
            checks={k:report["predictions"][k] for k in ["writer","fitted_0"]},
            sms=sms["test"], ag={k:ag["test"][k] for k in ["intact","written","edit(1)"]},
            tiny={k:v["macro_f1"] for k,v in report["scores"].items()})
Path(__file__).with_name("src").joinpath("data.json").write_text(json.dumps(data,separators=(",",":")))
