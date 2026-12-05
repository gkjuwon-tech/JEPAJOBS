"""Frozen language features and conditioning blocks for the latent predictor."""
from dataclasses import dataclass
import logging

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer, FineGrainedFP8Config


LOG = logging.getLogger("jepa.conditioner")


@dataclass(frozen=True)
class Condition:
    hidden: torch.Tensor
    mask: torch.Tensor

    def repeat(self, count):
        return Condition(self.hidden.repeat_interleave(count, dim=0), self.mask.repeat_interleave(count, dim=0))

    def mean(self):
        # [B, T, H] weighted by the observed token mask -> [B, H].
        return (self.hidden.float() * self.mask.unsqueeze(-1)).sum(1) / self.mask.sum(1, keepdim=True)


def checked_loading(info, label):
    failures = {}
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        values = info.get(key) or ()
        if values:
            failures[key] = list(values)[:12]
    if failures:
        LOG.error("%s checkpoint mismatch: %s", label, failures)
        raise ValueError(f"{label}: incompatible checkpoint; see key diagnostics {failures}")


def fp8_skip_modules(config):
    skipped = ["lm_head", "visual", "ngram_embedding"]
    with torch.device("meta"):
        blueprint = AutoModelForImageTextToText.from_config(config, trust_remote_code=False)
    # Narrow router gates and other untiled linear weights require their native
    # dtype. On-load FP8 conversion would otherwise leave missing scale tensors.
    skipped.extend(
        name for name, module in blueprint.named_modules()
        if type(module) is nn.Linear and (module.in_features % 128 or module.out_features % 128)
    )
    return skipped


class FrozenLanguageModel:
    """Text-only forwards through the language tower of a frozen public checkpoint."""

    def __init__(self, owner, body, head, tokenizer, family, hidden_dim, max_tokens, eos_ids):
        self.owner = owner.eval().requires_grad_(False)
        self.body = body
        self.head = head
        self.tokenizer = tokenizer
        self.family = family
        self.hidden_dim = hidden_dim
        self.max_tokens = max_tokens
        self.embedding = body.get_input_embeddings()
        self.embed_dim = self.embedding.weight.shape[1]
        self.vocab_size = self.embedding.weight.shape[0]
        self.eos_ids = frozenset(eos_ids)
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = next(iter(self.eos_ids), None)
        if self.pad_id is None or not self.eos_ids or not all(0 <= token < self.vocab_size for token in (self.pad_id, *self.eos_ids)):
            raise ValueError("LLM tokenizer and model have incompatible PAD/EOS IDs")
        if len(tokenizer) > self.vocab_size or max_tokens < 8:
            raise ValueError(f"LLM vocabulary or text budget mismatch: tokenizer={len(tokenizer)}, model={self.vocab_size}, max_tokens={max_tokens}")
        self.anchor_id = self.pad_id

    @property
    def device(self):
        return self.embedding.weight.device

    @property
    def dtype(self):
        return self.embedding.weight.dtype

    @classmethod
    def load(cls, settings, device, dtype):
        model_id = settings["model_id"]
        revision = settings.get("revision")
        config = AutoConfig.from_pretrained(model_id, revision=revision, trust_remote_code=False)
        family = config.model_type
        if family not in ("gemma4", "qwen4_moe", "qwen4"):
            raise ValueError(f"{model_id}: unsupported model_type={family!r}; expected Gemma 4 or Qwen4")
        token_args = {"subfolder": "tokenizer-compat"} if family.startswith("qwen4") else {}
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False, **token_args)
        if not tokenizer.chat_template:
            raise ValueError(f"{model_id}: tokenizer does not contain a chat template")
        options = {"dtype": dtype, "revision": revision, "trust_remote_code": False, "output_loading_info": True,
                   "device_map": {"": str(device)}}
        weight_format = settings.get("weight_format", "native")
        if weight_format == "fp8":
            if torch.device(device).type != "cuda" or torch.cuda.get_device_capability(device) < (8, 9):
                raise ValueError(f"{model_id}: FP8 weights require NVIDIA compute capability 8.9 or later")
            # The Qwen4 experts are packed 3-D weights. Fine-grained FP8 supports
            # those weights and input backpropagation through frozen expert layers.
            options["quantization_config"] = FineGrainedFP8Config(
                modules_to_not_convert=fp8_skip_modules(config),
            )
        elif weight_format != "native":
            raise ValueError(f"{model_id}: unknown weight format {weight_format!r}")
        try:
            owner, info = AutoModelForImageTextToText.from_pretrained(model_id, config=config, **options)
        except (torch.OutOfMemoryError, MemoryError) as error:
            raise RuntimeError(f"{model_id}: insufficient memory on {device}; use the documented track, lower batch/context, or provision memory") from error
        except (AttributeError, TypeError, ValueError, OSError, ImportError) as error:
            raise RuntimeError(f"{model_id}@{revision or 'main'}: checkpoint loading failed on {device}: {error}") from error
        checked_loading(info, model_id)
        if weight_format == "fp8" and family == "qwen4_moe":
            expert_weights = [module.gate_up_proj for name, module in owner.named_modules()
                              if name.endswith(".experts") and hasattr(module, "gate_up_proj")]
            if not expert_weights or not all(weight.dtype == torch.float8_e4m3fn for weight in expert_weights):
                raise ValueError(f"{model_id}: requested FP8, but the MoE projections were not loaded in FP8")
        body = getattr(getattr(owner, "model", None), "language_model", None)
        head = owner.get_output_embeddings()
        if not isinstance(body, nn.Module) or not isinstance(head, nn.Module):
            raise ValueError(f"{model_id}: checkpoint must expose model.language_model and a vocabulary head")
        text_cfg = config.get_text_config()
        embedding_dim = int(text_cfg.hidden_size)
        residual_streams = int(getattr(text_cfg, "hc_count", 1)) if family.startswith("qwen4") else 1
        eos = owner.generation_config.eos_token_id or tokenizer.eos_token_id
        eos_ids = [eos] if isinstance(eos, int) else eos
        if not eos_ids:
            raise ValueError(f"{model_id}: missing EOS ID")
        lm = cls(owner, body, head, tokenizer, family, embedding_dim * residual_streams,
                 int(settings["max_tokens"]), eos_ids)
        if lm.embed_dim != embedding_dim:
            raise ValueError(f"{model_id}: embedding width {lm.embed_dim} differs from text config {embedding_dim}")
        LOG.info("Loaded frozen %s (%s), embedding width %d, residual width %d on %s",
                 model_id, family, lm.embed_dim, lm.hidden_dim, lm.device)
        return lm

    def tokenize(self, texts):
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Expected one or more non-empty prompt strings")
        tokens = self.tokenizer(list(texts), padding=True, truncation=True, max_length=self.max_tokens,
                                return_tensors="pt")
        ids = tokens["input_ids"].to(self.device)
        mask = tokens["attention_mask"].to(self.device).bool()
        if ids.ndim != 2 or mask.shape != ids.shape or not mask.any(1).all():
            raise ValueError(f"Tokenizer must return non-empty token masks, received {tuple(ids.shape)}, {tuple(mask.shape)}")
        return ids, mask

    def encode_ids(self, ids, mask):
        with torch.no_grad():
            outputs = self.body(input_ids=ids, attention_mask=mask, output_hidden_states=True,
                                use_cache=False, return_dict=True)
            states = outputs.hidden_states
            if states is None or len(states) < 3:
                raise ValueError(f"{self.family}: expected at least three hidden states")
            hidden = states[-3]
            # Qwen4 exposes its expanded hyper-connection residual directly.
            if hidden.shape != (*ids.shape, self.hidden_dim):
                raise ValueError(f"{self.family}: hidden_states[-3] expected {(*ids.shape, self.hidden_dim)}, got {tuple(hidden.shape)}")
            if not torch.isfinite(hidden).all():
                raise ValueError(f"{self.family}: non-finite frozen hidden state")
        return Condition(hidden, mask)

    def encode(self, texts):
        return self.encode_ids(*self.tokenize(texts))

    def chat_ids(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("The ideation prompt must contain text")
        options = {"enable_thinking": False, "thinking": False} if self.family.startswith("qwen4") else {}
        formatted = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, **options
        )
        ids = self.tokenizer(formatted, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        if ids.ndim != 2 or ids.numel() == 0:
            raise ValueError("The chat template returned no input IDs")
        if ids.shape[1] > self.max_tokens:
            # Keep the chat delimiters and the assistant role at the end.
            cutoff = self.max_tokens // 2
            ids = torch.cat((ids[:, :cutoff], ids[:, -(self.max_tokens - cutoff):]), dim=1)
        return ids

    def decode_forward(self, ids, mask, embeddings=None, cache=None, use_cache=False, logits_slice=None):
        extra = {}
        if embeddings is not None:
            if self.family == "gemma4" and getattr(self.body, "hidden_size_per_layer_input", 0):
                # Gemma cannot infer a token identity from an arbitrary soft slot.
                extra["per_layer_inputs"] = self.body.get_per_layer_inputs(ids)
            if self.family.startswith("qwen4") and getattr(self.body.config, "ple_layer_ids", None):
                extra["ple_input_ids"] = ids
        call = {"inputs_embeds": embeddings} if embeddings is not None else {"input_ids": ids}
        if cache is not None:
            extra["cache"] = cache
        output = self.body(**call, **extra, attention_mask=mask, use_cache=use_cache, return_dict=True)
        hidden = output.last_hidden_state
        if hidden.ndim != 3 or hidden.size(-1) != self.embed_dim:
            raise ValueError(f"{self.family}: decoder width mismatch, got {tuple(hidden.shape)}")
        selected = hidden[:, logits_slice, :] if logits_slice is not None else hidden
        logits = self.head(selected)
        cap = getattr(self.body.config, "final_logit_softcapping", None)
        if cap:
            logits = cap * torch.tanh(logits / cap)
        next_cache = getattr(output, "cache", None)
        if next_cache is None:
            next_cache = getattr(output, "past_key_values", None)
        if use_cache and next_cache is None:
            raise ValueError(f"{self.family}: cached decoding requested but the LLM returned no cache")
        return logits.float(), next_cache


class CrossAttnConditioner(nn.Module):
    def __init__(self, predictor_dim, conditioning_dim, heads):
        super().__init__()
        if predictor_dim % heads:
            raise ValueError("Cross-attention width must be divisible by cross_heads")
        self.q_norm = nn.LayerNorm(predictor_dim)
        self.context_norm = nn.LayerNorm(conditioning_dim)
        self.context_proj = nn.Linear(conditioning_dim, predictor_dim, bias=False)
        self.attn = nn.MultiheadAttention(predictor_dim, heads, batch_first=True)
        self.scale = nn.Parameter(torch.tensor(0.10))

    def forward(self, sequence, condition):
        if sequence.ndim != 3 or condition.hidden.ndim != 3 or condition.mask.shape != condition.hidden.shape[:2]:
            raise ValueError("Cross-attention expects sequence [B, N, P], language [B, T, H] and a mask [B, T]")
        # Project the frozen context into the predictor width before cross attention.
        keys = self.context_proj(self.context_norm(condition.hidden.to(sequence.dtype)))
        delta, _ = self.attn(self.q_norm(sequence), keys, keys, key_padding_mask=~condition.mask, need_weights=False)
        return sequence + self.scale.to(sequence.dtype) * delta


class ModalityProjector(nn.Module):
    def __init__(self, dim, domains, rank=24):
        super().__init__()
        self.dim = dim
        self.domains = domains
        self.down = nn.Parameter(torch.empty(domains, rank, dim))
        self.up = nn.Parameter(torch.zeros(domains, dim, rank))
        self.bias = nn.Parameter(torch.zeros(domains, 1, dim))
        nn.init.normal_(self.down, std=dim ** -0.5)

    def forward(self, values, domain_ids):
        if values.ndim != 3 or values.shape[-1] != self.dim or domain_ids.shape != values.shape[:1]:
            raise ValueError(f"ModalityProjector expects [B, M, {self.dim}] and [B]")
        # [B, M, D] x [B, K, D] -> [B, M, K] -> [B, M, D].
        reduced = torch.einsum("bmd,bkd->bmk", values, self.down[domain_ids])
        adapted = torch.einsum("bmk,bdk->bmd", F.gelu(reduced), self.up[domain_ids])
        return values + adapted + self.bias[domain_ids]
