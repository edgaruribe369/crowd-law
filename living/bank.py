"""A bank of sleeping patches under one frozen language model.

  bank = Bank()                       loads the frozen model (SmolLM2-135M) and the map of its neurons
  bank.read(text)                     the text wakes the patch whose bell is loudest, or a new patch is born; the awake patch learns from the text
  bank.wake_for(question)             the patch with the loudest bell and how loud it is; set your own level below which nobody wakes
  bank.answer(question)               the frozen model with this patch awake writes on; with nobody awake it is the untouched model

Bell: the mean state of layer 5, every neuron put on the same scale. Patch: rank 4 on the MLP matrices of layers 15 to 29, 0.19% of the model."""
import os
import random
import zlib
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)


def parts(text):
    """the opening (whole sentences, at least twelve words) and the other sentences"""
    s = [x.strip(". ") + "." for x in text.split(". ")]; k = 1
    while k < len(s) and len(" ".join(s[:k]).split()) < 12: k += 1
    return " ".join(s[:k]), s[k:]


class Slot(torch.nn.Module):
    """Wraps one linear layer. With nobody awake it returns exactly what the layer returns."""
    def __init__(self, base): super().__init__(); self.base = base; self.patch = None
    def forward(self, x):
        y = self.base(x)
        return y if self.patch is None else y + x @ self.patch[0] @ self.patch[1]


class Bank:
    EAR, FIRST, RANK, STEPS, RATE = 5, 15, 4, 16, .01

    def __init__(self, model="HuggingFaceTB/SmolLM2-135M"):
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32).eval()
        for p in self.model.parameters(): p.requires_grad_(False)
        self.slots = []
        for layer in self.model.model.layers[self.FIRST:]:
            for name in ("up_proj", "down_proj"): slot = Slot(getattr(layer.mlp, name)); setattr(layer.mlp, name, slot); self.slots.append(slot)
        z = np.load(os.path.join(HERE, "map_smollm2_135m.npz")); self.map = {k: (z[k + "_center"], z[k + "_scale"]) for k in ("text", "opening", "question")}; self.known = float(z["known"])
        self.patches, self.bells, self.openings, self.count = [], [], [], []

    def ids(self, text): return self.tok(text, add_special_tokens=False)["input_ids"]

    def wake(self, patch):
        for slot, ab in zip(self.slots, patch or [None] * len(self.slots)): slot.patch = ab

    @torch.no_grad()
    def hear(self, text, kind):
        """the mean state of the listening layer, without the very first token; the patches live above it and can't change it"""
        h = self.model.model(input_ids=torch.tensor([self.ids(text)]), output_hidden_states=True, use_cache=False).hidden_states[self.EAR][0, 1:].mean(0).numpy()
        return (h - self.map[kind][0]) / self.map[kind][1]

    def read(self, text):
        """returns (number of the patch, 'born' or 'woken', loudness of the loudest bell)"""
        x, o = self.hear(text, "text"), self.hear(parts(text)[0], "opening")
        loud = unit(np.stack(self.bells)) @ unit(x) if self.bells else np.array([-1.]); j = int(loud.argmax()); event = "woken"
        if loud[j] <= self.known:
            j, event = len(self.patches), "born"; g = torch.Generator().manual_seed(1000 + j)
            self.patches.append([(torch.randn(s.base.in_features, self.RANK, generator=g) / s.base.in_features ** .5, torch.zeros(self.RANK, s.base.out_features)) for s in self.slots])
            self.bells.append(np.zeros_like(x)); self.openings.append(np.zeros_like(o)); self.count.append(0)
        n = self.count[j]; self.bells[j] = (self.bells[j] * n + x) / (n + 1); self.openings[j] = (self.openings[j] * n + o) / (n + 1); self.count[j] += 1
        self.patches[j] = self.learn(self.patches[j], text); return j, event, float(loud.max())

    def learn(self, patch, text):
        """a few small steps on this text, each with the sentences in a new order, so that the order isn't learned by heart"""
        first, rest = parts(text); dice = random.Random(zlib.crc32(text.encode()))
        patch = [(a.clone().requires_grad_(True), b.clone().requires_grad_(True)) for a, b in patch]; opt = torch.optim.Adam([t for ab in patch for t in ab], lr=self.RATE, betas=(.9, .99)); self.wake(patch)
        for step in range(self.STEPS):
            for g in opt.param_groups: g["lr"] = self.RATE * min(1, (step + 1) / 3) * (1 - .7 * step / self.STEPS)
            dice.shuffle(rest); x = torch.tensor([self.ids(" ".join([first] + rest))])
            loss = F.cross_entropy(self.model(input_ids=x, use_cache=False).logits[0, 7:-1], x[0, 8:]); opt.zero_grad(); loss.backward(); opt.step()
        self.wake(None); return [(a.detach(), b.detach()) for a, b in patch]

    def wake_for(self, question):
        y = self.hear(question, "question"); loud = unit(np.stack(self.openings)) @ unit(y); return int(loud.argmax()), float(loud.max())

    @torch.no_grad()
    def answer(self, question, patch=None, tokens=6):
        """greedy writing with this patch awake (None: nobody)"""
        self.wake(None if patch is None else self.patches[patch]); x = self.ids(question); n = len(x)
        for _ in range(tokens): x.append(int(self.model(input_ids=torch.tensor([x]), use_cache=False).logits[0, -1].argmax()))
        self.wake(None); return self.tok.decode(x[n:])
