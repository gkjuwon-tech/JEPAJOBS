"""Frozen embedding-space decoding and hard-string round-trip optimization."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from models.energy_field import IDEA_SLOTS


TRANSLATION_PROMPT = (
    "Translate the latent plan into a concrete, implementable proposal. Preserve its intended domain, language, "
    "constraints and causal steps. State the proposed intervention and how its effects can be observed."
)


class LatentToSoftPrompt(nn.Module):
    def __init__(self, latent_dim, hidden_dim, embed_dim):
        super().__init__()
        self.latent_dim = latent_dim
        self.project = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, embed_dim))

    def forward(self, z):
        if z.ndim != 3 or z.shape[1:] != (IDEA_SLOTS, self.latent_dim):
            raise ValueError(f"Soft prompt expects [B, {IDEA_SLOTS}, {self.latent_dim}], got {tuple(z.shape)}")
        # [B, 16, D] -> [B, 16, E]; match decoder token radii when injecting.
        return self.project(z.float())


@dataclass(frozen=True)
class Decoded:
    text: str
    ids: torch.Tensor
    support: torch.Tensor | None


class FrozenTranslator:
    def __init__(self, language, max_new_tokens, temperature, top_k):
        self.language = language
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_k = int(top_k)
        invalid = set(language.tokenizer.all_special_ids) - language.eos_ids
        # EOS is handled separately so empty responses are not rewarded.
        self.blocked = sorted(token for token in invalid if 0 <= token < language.vocab_size)
        self.eos = sorted(language.eos_ids)
        usable = language.vocab_size - len(self.blocked) - len(self.eos)
        if self.max_new_tokens < 1 or not self.temperature > 0 or not 1 <= self.top_k <= usable:
            raise ValueError(f"Invalid decoding limits: max_new_tokens={self.max_new_tokens}, temperature={self.temperature}, top_k={self.top_k}")

    def translation_prefix(self):
        return self.language.chat_ids(TRANSLATION_PROMPT)

    def assemble(self, prefix, soft, suffix=None):
        if soft is None:
            ids = prefix if suffix is None else torch.cat((prefix, suffix), dim=1)
            return ids, None
        if soft.shape != (1, IDEA_SLOTS, self.language.embed_dim):
            raise ValueError(f"Expected injected prompt [1, 16, {self.language.embed_dim}], got {tuple(soft.shape)}")
        # Token IDs for frozen model-specific per-layer lookups. They do not choose the slot embeddings.
        anchors = torch.full((1, IDEA_SLOTS), self.language.anchor_id, device=prefix.device, dtype=prefix.dtype)
        prefix_emb = self.language.embedding(prefix)
        target_rms = prefix_emb.float().square().mean().clamp_min(1e-8).sqrt()
        injected = soft.float() / soft.float().square().mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        injected = (injected * target_rms).to(prefix_emb.dtype)
        embeddings = [prefix_emb, injected]
        ids = [prefix, anchors]
        if suffix is not None:
            embeddings.append(self.language.embedding(suffix))
            ids.append(suffix)
        # [1, prefix+16+suffix, E]
        return torch.cat(ids, dim=1), torch.cat(embeddings, dim=1)

    @torch.no_grad()
    def generate(self, prefix, soft=None, generator=None, sample=False):
        ids, embeddings = self.assemble(prefix, soft)
        mask = torch.ones_like(ids, dtype=torch.bool)
        tokens, supports = [], []
        cache = None
        for index in range(self.max_new_tokens):
            values, cache = self.language.decode_forward(ids, mask, embeddings, cache, use_cache=True,
                                                         logits_slice=slice(-1, None))
            logits = values[0, 0]
            logits[self.blocked] = -torch.inf
            if index < min(3, self.max_new_tokens - 1):
                logits[self.eos] = -torch.inf
            if not torch.isfinite(logits).any() or torch.isnan(logits).any():
                raise ValueError("Frozen translator produced invalid token logits")
            if sample:
                top_logits, support = (logits / self.temperature).topk(self.top_k)
                selected = torch.multinomial(top_logits.softmax(dim=-1), 1, generator=generator)
                token = support.gather(0, selected)
                supports.append(support)
            else:
                token = logits.argmax().view(1)
            tokens.append(token)
            if int(token[0]) in self.language.eos_ids:
                break
            ids = token.view(1, 1)
            embeddings = None
            mask = torch.cat((mask, torch.ones((1, 1), dtype=torch.bool, device=mask.device)), dim=1)
        response_ids = torch.cat(tokens).unsqueeze(0)
        text = self.language.tokenizer.decode(response_ids[0].tolist(), skip_special_tokens=True).strip()
        return Decoded(text, response_ids, torch.stack(supports) if sample else None)

    def log_policy(self, prefix, soft, response, kl_weight):
        if response.support is None:
            raise ValueError("Policy scoring requires a sampled response with recorded support")
        suffix = response.ids[:, :-1]
        length = response.ids.size(1)
        ids, embeds = self.assemble(prefix, soft, suffix)
        start = prefix.size(1) + IDEA_SLOTS - 1
        logits, _ = self.language.decode_forward(ids, torch.ones_like(ids, dtype=torch.bool), embeds,
                                                 logits_slice=slice(start, start + length))
        policy = (logits[0] / self.temperature).gather(dim=-1, index=response.support).log_softmax(dim=-1)
        taken = response.support == response.ids.transpose(0, 1)
        if not taken.sum(1).eq(1).all():
            raise ValueError("A sampled token is missing from its logged support")
        log_probability = policy.masked_select(taken).sum()
        kl = policy.new_zeros(())
        if kl_weight:
            with torch.no_grad():
                base_ids, _ = self.assemble(prefix, None, suffix)
                start = prefix.size(1) - 1
                baseline, _ = self.language.decode_forward(
                    base_ids, torch.ones_like(base_ids, dtype=torch.bool), logits_slice=slice(start, start + length)
                )
                reference = (baseline[0] / self.temperature).gather(-1, response.support).log_softmax(-1)
            kl = (policy.exp() * (policy - reference)).sum(-1).mean()
        return log_probability, kl


class RoundTripConsistencyLoss(nn.Module):
    """Use the cosine of the decoded hard text and the planned latent direction."""

    def __init__(self, language, action_embedding):
        super().__init__()
        self.language = language
        self.action_embedding = action_embedding

    @torch.no_grad()
    def similarities(self, texts, z):
        if len(texts) != z.size(0) or z.ndim != 3:
            raise ValueError("Round-trip metric expects one text for each [M, D] trajectory")
        target = z.float().mean(dim=1)
        result = torch.zeros(len(texts), device=z.device)
        valid = [index for index, text in enumerate(texts) if text.strip()]
        if valid:
            condition = self.language.encode([texts[index] for index in valid])
            # Reuse the Phase A grounded action projection; its weights stay frozen.
            observed = self.action_embedding(condition).float().to(z.device)
            if observed.shape != target[valid].shape:
                raise ValueError("Round-trip action embedding width differs from the planned latent")
            result[valid] = F.cosine_similarity(observed, target[valid], dim=-1)
        return result

    def compare(self, translator, prefixes, soft, z, generator):
        if len(prefixes) != z.size(0) or soft.size(0) != z.size(0):
            raise ValueError("Round-trip batch sizes do not match")
        sampled, baseline = [], []
        for index, prefix in enumerate(prefixes):
            sampled.append(translator.generate(prefix, soft[index:index + 1], generator=generator, sample=True))
            baseline.append(translator.generate(prefix, soft[index:index + 1]))
        score = self.similarities([record.text for record in sampled], z)
        reference = self.similarities([record.text for record in baseline], z)
        return sampled, score, reference

    def forward(self, translator, prefixes, soft, z, kl_weight, generator, include_text=False):
        sampled, score, reference = self.compare(translator, prefixes, soft, z, generator)
        # d E[1-cos]/d theta = E[(cos_baseline-cos_sample)*d log p(sample)/d theta].
        losses, kls = [], []
        for index, (prefix, response) in enumerate(zip(prefixes, sampled, strict=True)):
            probability, kl = translator.log_policy(prefix, soft[index:index + 1], response, kl_weight)
            losses.append((reference[index] - score[index]) * probability)
            kls.append(kl)
        kl = torch.stack(kls).mean()
        metrics = {"loss": torch.stack(losses).mean() + kl_weight * kl,
                   "distance": (1 - score).mean(), "cosine": score.mean(),
                   "baseline_cosine": reference.mean(), "kl": kl}
        if include_text:
            metrics["responses"] = [record.text for record in sampled]
        return metrics
