"""Per-protein ESM-2 (35M) representations, computed once and cached.

For every wild-type protein of length L we store:
  * ``masked_logp`` (L, 20): log-probabilities of the 20 amino acids at position i when position i
    is masked (the "masked-marginal" scoring of Meier et al. 2021). One batched forward pass with
    L masked copies of the sequence.
  * ``emb`` (L, 480): last-layer embedding of each residue from the unmasked sequence.
  * ``contacts`` (L, L): predicted residue-residue contact probabilities from ESM's attention maps
    (symmetrize + APC + the checkpoint's own logistic-regression contact head, as in
    Rao et al. 2021 / fair-esm). Used as a structure-free proxy for residue burial.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("USE_TF", "0")  # this machine's TensorFlow build crashes on import

import numpy as np
import torch
from safetensors.numpy import load_file

AA = "ACDEFGHIKLMNPQRSTVWY"
MODEL_DIR = Path("models/esm2_t12_35M_UR50D")
CACHE = Path("data/processed/esm_cache.npz")


def apc(x: torch.Tensor) -> torch.Tensor:
    """Average product correction over the last two dims."""
    a1 = x.sum(-1, keepdims=True)
    a2 = x.sum(-2, keepdims=True)
    a12 = x.sum((-1, -2), keepdims=True)
    return x - a1 * a2 / a12


def symmetrize(x: torch.Tensor) -> torch.Tensor:
    return x + x.transpose(-1, -2)


class ESM:
    def __init__(self, model_dir: Path = MODEL_DIR):
        from transformers import EsmForMaskedLM, EsmTokenizer
        from transformers.utils import logging
        logging.set_verbosity_error()
        self.tok = EsmTokenizer.from_pretrained(model_dir)
        self.model = EsmForMaskedLM.from_pretrained(model_dir).eval()
        # ESM-2 ties the LM output layer to the input embeddings; fail loudly if that broke
        assert self.model.lm_head.decoder.weight.data_ptr() == self.model.esm.embeddings.word_embeddings.weight.data_ptr()
        w = load_file(str(model_dir / "model.safetensors"))
        self.contact_w = torch.tensor(w["esm.contact_head.regression.weight"])  # (1, layers*heads)
        self.contact_b = torch.tensor(w["esm.contact_head.regression.bias"])
        self.aa_ids = torch.tensor([self.tok.convert_tokens_to_ids(a) for a in AA])

    @torch.no_grad()
    def protein(self, seq: str) -> dict[str, np.ndarray]:
        L = len(seq)
        ids = self.tok([seq], return_tensors="pt")["input_ids"]          # <cls> seq <eos>
        out = self.model(input_ids=ids, output_hidden_states=True, output_attentions=True)
        emb = out.hidden_states[-1][0, 1 : L + 1].numpy()
        att = torch.stack(out.attentions, dim=1)[0]                       # (layers, heads, T, T)
        att = att[..., 1 : L + 1, 1 : L + 1].reshape(-1, L, L)           # drop <cls>/<eos>
        feats = apc(symmetrize(att)).permute(1, 2, 0)                      # (L, L, layers*heads)
        contacts = torch.sigmoid(feats @ self.contact_w.T + self.contact_b).squeeze(-1).numpy()
        masked = ids.repeat(L, 1)
        masked[torch.arange(L), torch.arange(L) + 1] = self.tok.mask_token_id
        logits = self.model(input_ids=masked).logits[torch.arange(L), torch.arange(L) + 1]
        logp = torch.log_softmax(logits[:, self.aa_ids], dim=-1).numpy()  # renormalised over 20 AAs
        return {"masked_logp": logp.astype(np.float32), "emb": emb.astype(np.float32),
                "contacts": contacts.astype(np.float32)}


def compute_cache(prot_seqs: dict[str, str], log=print) -> dict[str, dict[str, np.ndarray]]:
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=False)
        names = sorted({k.split("::")[0] for k in z.files})
        if set(names) >= set(prot_seqs):
            return {n: {f: z[f"{n}::{f}"] for f in ("masked_logp", "emb", "contacts")} for n in prot_seqs}
    torch.set_num_threads(8)
    esm = ESM()
    res = {}
    for i, (name, seq) in enumerate(sorted(prot_seqs.items())):
        res[name] = esm.protein(seq)
        if (i + 1) % 25 == 0 or i + 1 == len(prot_seqs):
            log(f"  ESM-2: {i + 1}/{len(prot_seqs)} proteins")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **{f"{n}::{f}": v for n, d in res.items() for f, v in d.items()})
    return res
