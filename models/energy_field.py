"""Single action-conditioned V-JEPA latent field and monotone Adam planner."""
from dataclasses import dataclass
import logging
import math
from pathlib import Path
import pickle
import re

from huggingface_hub import hf_hub_download
from peft import LoraConfig, inject_adapter_in_model
import torch
from torch import nn
from torch.nn import functional as F
from transformers import VJEPA2Model
from transformers.models.vjepa2.modeling_vjepa2 import VJEPA2Layer

from data.preprocess_traces import DOMAINS
from models.conditioner import Condition, CrossAttnConditioner, ModalityProjector, checked_loading


LOG = logging.getLogger("jepa.world")
IDEA_SLOTS = 16
LORA_LAYERS = r".*(?:attention\.(?:query|key|value|proj)|mlp\.(?:fc1|fc2))"
WMS_REVISION = "9b9c41ef249466630dbf1a20e78391865d07b3b9"


def load_vjepa(model_id, dimension, revision=None):
    try:
        model, info = VJEPA2Model.from_pretrained(
            model_id, revision=revision, dtype=torch.float32,
            output_loading_info=True, trust_remote_code=False,
        )
    except (OSError, RuntimeError, ValueError, AttributeError) as error:
        raise RuntimeError(f"{model_id}@{revision or 'main'}: V-JEPA 2 checkpoint load failed: {error}") from error
    checked_loading(info, model_id)
    if model.config.hidden_size != dimension:
        raise ValueError(f"{model_id}: expected backbone dim {dimension}, got {model.config.hidden_size}")
    predictor = getattr(model, "predictor", None)
    if getattr(model, "encoder", None) is None or not isinstance(getattr(predictor, "layer", None), nn.ModuleList):
        raise ValueError(f"{model_id}: expected VJEPA2 encoder and predictor.layer ModuleList")
    embedded = getattr(getattr(predictor, "embeddings", None), "predictor_embeddings", None)
    if not isinstance(embedded, nn.Linear) or not isinstance(predictor.proj, nn.Linear):
        raise ValueError(f"{model_id}: invalid predictor input/output projection keys")
    return model.eval().requires_grad_(False)


def wms_components(settings, config):
    value = settings["wms_predictor"]
    model_id = "facebook/jepa-wms"
    if config.hidden_size != 1408:
        raise ValueError("JEPA-WMs V-JEPA2-AC initialization requires a ViT-G backbone with jepa_dim=1408")
    if Path(value).is_file():
        path = Path(value)
    elif value in ("vjepa2_ac_droid.pth.tar", "vjepa2_ac_oss.pth.tar"):
        path = Path(hf_hub_download(model_id, value, revision=WMS_REVISION))
    else:
        raise ValueError(f"{value!r} is not a local AC predictor checkpoint or a supported {model_id} archive")
    try:
        saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    except (RuntimeError, OSError, ValueError, pickle.UnpicklingError) as error:
        raise ValueError(f"{path}: could not safely map the WMS tensor checkpoint: {error}") from error
    source = saved.get("predictor") if isinstance(saved, dict) else None
    if not isinstance(source, dict):
        raise ValueError(f"{path}: expected a top-level predictor tensor dictionary")
    state = {}
    for key, tensor in source.items():
        key = re.sub(r"^(?:(?:module|backbone|predictor|_orig_mod)\.)+", "", key)
        if key in state or not isinstance(tensor, torch.Tensor):
            raise ValueError(f"{path}: malformed or duplicate predictor key {key}")
        state[key] = tensor
    embed = state.get("predictor_embed.weight")
    note = f"{path}: WMS AC predictor"
    usable = sorted(state)
    if embed is None or embed.ndim != 2 or embed.shape[1] != config.hidden_size:
        raise ValueError(f"{note} expected predictor_embed.weight [P,1408]; available keys={usable[:12]}")
    width = int(embed.shape[0])
    found = sorted({int(key.split(".")[1]) for key in state if re.match(r"^predictor_blocks\.\d+\.", key)})
    if width != 1024 or found != list(range(24)):
        raise ValueError(f"{note} expected 24 layers of width 1024; found width={width}, layers={found}")
    layers = nn.ModuleList(VJEPA2Layer(config, hidden_size=width, num_attention_heads=16) for _ in found)
    in_proj = nn.Linear(config.hidden_size, width)
    norm = nn.LayerNorm(width, eps=1e-6)
    out = nn.Linear(width, config.hidden_size)

    def require(key):
        if key not in state:
            raise ValueError(f"{note} missing {key}; sample keys={usable[:12]}")
        return state[key]

    in_proj.load_state_dict({name: require(f"predictor_embed.{name}") for name in ("weight", "bias")})
    norm.load_state_dict({name: require(f"predictor_norm.{name}") for name in ("weight", "bias")})
    out.load_state_dict({name: require(f"predictor_proj.{name}") for name in ("weight", "bias")})
    for index, layer in enumerate(layers):
        prefix = f"predictor_blocks.{index}."
        converted = {}
        for name in layer.state_dict():
            if name.startswith(("attention.query.", "attention.key.", "attention.value.")):
                _, operation, param = name.split(".")
                packed = require(prefix + f"attn.qkv.{param}")
                if packed.shape[0] != 3 * width:
                    raise ValueError(f"{note} {prefix}attn.qkv.{param} must have leading size {3 * width}")
                converted[name] = packed.chunk(3, dim=0)[("query", "key", "value").index(operation)]
            elif name.startswith("attention."):
                converted[name] = require(prefix + name.replace("attention.", "attn.", 1))
            else:
                converted[name] = require(prefix + name)
        layer.load_state_dict(converted, strict=True)
    LOG.info("Initialized V-JEPA2-AC predictor blocks from %s with the latent action adapter", path)
    return in_proj, layers, norm, out


@dataclass(frozen=True)
class Prediction:
    future: torch.Tensor
    logits: torch.Tensor


@dataclass(frozen=True)
class EnergyTerms:
    energy: torch.Tensor
    friction: torch.Tensor
    empowerment: torch.Tensor
    compression: torch.Tensor
    trust: torch.Tensor
    instability: torch.Tensor

    def values(self):
        return {name: float(value.detach().mean()) for name, value in vars(self).items()}


@dataclass(frozen=True)
class Plan:
    z: torch.Tensor
    history: list[dict]
    domain: torch.Tensor


class FrictionHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.network = nn.Sequential(nn.LayerNorm(dim * 2), nn.Linear(dim * 2, dim // 2),
                                     nn.SiLU(), nn.Linear(dim // 2, 2))

    def forward(self, predicted, action):
        # [B, M, 2] logits for friction and retention.
        return self.network(torch.cat((predicted, action), dim=-1))


class CompressionProgress(nn.Module):
    def __init__(self, dim, bottleneck):
        super().__init__()
        if not 0 < bottleneck < dim:
            raise ValueError("bottleneck_dim must be positive and smaller than jepa_dim")
        self.encoder = nn.Sequential(nn.Linear(dim, bottleneck), nn.Tanh())
        self.decoder = nn.Linear(bottleneck, dim)

    def statistics(self, states):
        # [B, M, D] -> [B, M, K] -> fractional coding cost [B, M].
        code = self.encoder(states)
        prediction = self.decoder(code)
        reconstruction = (prediction.float() - states.float()).square().mean(-1)
        power = states.float().square().mean(-1)
        rate = torch.log1p(9 * code.float().square()).mean(-1)
        return reconstruction / (power + 0.15) + 0.12 * rate

    def forward(self, base, future, instability):
        # Reward reduction in coding cost and useful state change; penalize collapse and local noise.
        before = self.statistics(base)
        after = self.statistics(future)
        novelty = (future.float() - base.float()).square().mean(-1)
        coherence = F.cosine_similarity(base.float(), future.float(), dim=-1)
        prog = torch.tanh(before - after) + 0.30 * torch.tanh(novelty) * coherence
        collapse = (0.15 - future.float().square().mean(-1).add(1e-6).sqrt()).clamp_min(0)
        return (prog - 0.40 * collapse - 0.12 * instability).mean(dim=1)


class JEPAJobsWorldModel(nn.Module):
    def __init__(self, backbone, hidden_dim, settings, energy):
        super().__init__()
        self.dim = int(backbone.config.hidden_size)
        self.energy_config = energy.copy()
        self.patches_per_frame = (backbone.config.crop_size // backbone.config.patch_size) ** 2
        if settings.get("wms_predictor"):
            self.state_in, self.layers, self.norm, self.output = wms_components(settings, backbone.config)
        else:
            predictor = backbone.predictor
            self.state_in = predictor.embeddings.predictor_embeddings
            self.layers = predictor.layer
            self.norm = predictor.layernorm
            self.output = predictor.proj
        for module in (self.state_in, self.layers, self.norm, self.output):
            module.requires_grad_(False)
        self.layers = inject_adapter_in_model(LoraConfig(
            r=int(settings["lora_rank"]), lora_alpha=int(settings["lora_alpha"]),
            lora_dropout=float(settings["lora_dropout"]), target_modules=LORA_LAYERS, bias="none",
        ), self.layers)
        if not any("lora_A" in key for key, _ in self.layers.named_parameters()):
            raise ValueError("No expected V-JEPA attention/MLP modules matched LoRA")
        width = self.state_in.out_features
        every = int(settings["cross_every"])
        if every < 1 or not len(self.layers):
            raise ValueError("cross_every and predictor depth must be positive")
        selected = set(range(0, len(self.layers), every)) | {len(self.layers) - 1}
        self.cross = nn.ModuleDict({str(index): CrossAttnConditioner(width, hidden_dim, int(settings["cross_heads"]))
                                    for index in sorted(selected)})
        self.modality = ModalityProjector(self.dim, len(DOMAINS))
        self.action_in = nn.Sequential(nn.Linear(self.dim, width), nn.SiLU())
        self.readout = nn.Parameter(torch.zeros(width))
        self.prior = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, width), nn.SiLU())
        self.state_prior = nn.Linear(width, self.dim)
        self.action_prior = nn.Linear(width, self.dim)
        self.domain_prior = nn.Linear(width, len(DOMAINS))
        self.friction_head = FrictionHead(self.dim)
        self.compression = CompressionProgress(self.dim, int(settings["bottleneck_dim"]))
        for key in ("epsilon", "initialization", "max_offset", "lr"):
            if not math.isfinite(float(energy[key])) or not 0 < float(energy[key]):
                raise ValueError(f"energy.{key} must be positive")
        for key in ("directions", "steps", "backtracks"):
            if int(energy[key]) < 1:
                raise ValueError(f"energy.{key} must be positive")
        for key in ("lambda_f", "lambda_e", "lambda_c", "trust_weight", "instability_weight"):
            if not math.isfinite(float(energy[key])) or not 0 <= float(energy[key]):
                raise ValueError(f"energy.{key} must be nonnegative")

    @classmethod
    def load(cls, settings, condition_dim, energy):
        backbone = load_vjepa(settings["model_id"], settings["jepa_dim"], settings.get("revision"))
        return cls(backbone, condition_dim, settings, energy)

    def priors(self, condition):
        features = self.prior(condition.mean())
        return self.state_prior(features), self.action_prior(features), self.domain_prior(features)

    def condition_action(self, condition):
        return self.action_prior(self.prior(condition.mean()))

    def predict(self, state, z, condition, domains):
        # Each candidate shares the current state. The single predictor sees state, action and next-state query tokens.
        if state.ndim != 2 or z.ndim != 3 or z.shape[0] != state.shape[0] or z.shape[-1] != self.dim or state.shape[1] != self.dim:
            raise ValueError(f"World predictor expected state [B, {self.dim}] and action [B, M, {self.dim}]")
        batch, slots, _ = z.shape
        states = self.modality(state.unsqueeze(1), domains).expand(-1, slots, -1)
        context = self.state_in(states)
        actions = self.action_in(z)
        query = context + self.readout
        sequence = torch.stack((context, actions, query), dim=2).reshape(batch * slots, 3, -1)
        positions = (torch.arange(3, device=z.device) * self.patches_per_frame).expand(batch * slots, -1)
        repeated = condition.repeat(slots)
        for index, layer in enumerate(self.layers):
            key = str(index)
            if key in self.cross:
                sequence = self.cross[key](sequence, repeated)
            sequence = layer(sequence, position_mask=positions)[0]
        # [B*M, 3, P] -> [B, M, D]
        future = self.output(self.norm(sequence[:, 2, :])).reshape(batch, slots, self.dim)
        logits = self.friction_head(future, z)
        return Prediction(future, logits)

    def forward(self, state, action, targets, friction, friction_mask, retention, retention_mask, condition, domains):
        prior_state, prior_action, domain_logits = self.priors(condition)
        forecast = self.predict(state, action.unsqueeze(1), condition, domains)
        future = forecast.future[:, 0, :].float()
        logits = forecast.logits[:, 0, :].float()
        prediction_loss = F.smooth_l1_loss(future, targets.float()) + 0.30 * (
            1 - F.cosine_similarity(future, targets.float()).mean()
        )
        signal_loss = F.binary_cross_entropy_with_logits(logits, torch.stack((friction, retention), dim=-1), reduction="none")
        mask = torch.stack((friction_mask, retention_mask), dim=-1)
        signal_loss = (signal_loss * mask).sum() / mask.sum().clamp_min(1)
        compression = self.compression.statistics(torch.stack((state, targets), dim=1)).mean()
        prior_loss = F.smooth_l1_loss(prior_state, state) + F.smooth_l1_loss(prior_action, action)
        domain_loss = F.cross_entropy(domain_logits, domains)
        total = prediction_loss + 0.70 * signal_loss + 0.20 * prior_loss + 0.10 * compression + 0.10 * domain_loss
        return {"loss": total, "prediction": prediction_loss, "signals": signal_loss,
                "codec": compression, "prior": prior_loss, "domain": domain_loss}

    def directions(self, z, seed):
        generator = torch.Generator(device=z.device).manual_seed(seed)
        shape = (int(self.energy_config["directions"]), *z.shape)
        signs = torch.randint(0, 2, shape, device=z.device, generator=generator)
        return (signs.to(z.dtype) * 2 - 1) / self.dim ** 0.5

    def energy(self, state, z, condition, domains, anchor, directions):
        if directions.ndim != 4 or directions.shape[1:] != z.shape or not directions.size(0):
            raise ValueError("Perturbations must have shape [K, B, M, D]")
        cfg = self.energy_config
        epsilon = float(cfg["epsilon"])
        base = self.predict(state, z, condition, domains)
        # Mean of the symmetric finite differences [B, M, D]. Taylor asymmetry limits
        # exploitation of high-curvature regions outside the observed action support.
        spreads = []
        curvatures = []
        for direction in directions:
            plus = self.predict(state, z + epsilon * direction, condition, domains).future.float()
            minus = self.predict(state, z - epsilon * direction, condition, domains).future.float()
            derivative = (plus - minus) / (2 * epsilon)
            spreads.append(torch.log1p(derivative.square().sum(dim=-1)))
            second = (plus + minus - 2 * base.future.float()) / (epsilon ** 2)
            curvatures.append(second.square().mean(dim=-1).add(1e-8).sqrt())
        sensitivity = torch.stack(spreads).mean(dim=0)
        instability = torch.stack(curvatures).mean(dim=0)
        risk = base.logits.float().sigmoid()
        retention_weight = (domains != DOMAINS.index("gamefactory")).float().unsqueeze(1) * 0.25
        friction = ((1 - retention_weight) * risk[:, :, 0] + retention_weight * (1 - risk[:, :, 1])).mean(dim=1)
        empowerment = sensitivity.mean(dim=1)
        compression = self.compression(state.unsqueeze(1), base.future, instability)
        trust = (z - anchor.unsqueeze(1)).square().mean(dim=(1, 2))
        instability = instability.mean(dim=1)
        total = (cfg["lambda_f"] * friction - cfg["lambda_e"] * empowerment - cfg["lambda_c"] * compression
                 + cfg["trust_weight"] * trust + cfg["instability_weight"] * instability)
        return EnergyTerms(total, friction, empowerment, compression, trust, instability)

    def roll_idea_ball(self, condition, state=None, domains=None, seed=0, steps=None, on_step=None):
        if self.training:
            raise ValueError("Switch the world model to eval mode before running the latent planner")
        if torch.is_inference_mode_enabled():
            raise ValueError("Run the planner outside torch.inference_mode so action derivatives are available")
        cfg = self.energy_config
        steps = int(cfg["steps"] if steps is None else steps)
        if steps < 1:
            raise ValueError("Planning steps must be positive")
        with torch.no_grad():
            prior_state, anchor, domain_logits = self.priors(condition)
            state = prior_state if state is None else state.float()
            domains = domain_logits.argmax(dim=-1) if domains is None else domains
            generator = torch.Generator(device=anchor.device).manual_seed(seed)
            noise = torch.randn((anchor.size(0), IDEA_SLOTS, self.dim), generator=generator, device=anchor.device)
            noise = noise.clamp(-2.5, 2.5) * min(float(cfg["initialization"]), float(cfg["max_offset"]) / 2.5)
            initial = anchor.unsqueeze(1) + noise
            perturbations = self.directions(initial, seed + 1)
        with torch.enable_grad():
            z = nn.Parameter(initial)
            optimizer = torch.optim.Adam([z], lr=float(cfg["lr"]))
            with torch.no_grad():
                baseline = self.energy(state, z, condition, domains, anchor, perturbations)
            if not torch.isfinite(baseline.energy).all():
                raise ValueError("Initial planning energy is non-finite")
            history = []

            def record(step, accepted):
                with torch.no_grad():
                    offsets = (z - anchor.unsqueeze(1)).abs()
                    point = {"step": step, "accepted": accepted, **baseline.values(),
                             "z_rms": float(z.square().mean().sqrt()),
                             "clamped_fraction": float((offsets >= float(cfg["max_offset"]) - 1e-5).float().mean())}
                history.append(point)
                if on_step is not None:
                    on_step(point)

            record(0, True)
            for step in range(1, steps + 1):
                optimizer.zero_grad(set_to_none=True)
                score = self.energy(state, z, condition, domains, anchor, perturbations)
                z.grad, = torch.autograd.grad(score.energy.sum(), z)
                if not torch.isfinite(z.grad).all():
                    raise ValueError(f"Planner reached non-finite action gradient at step {step}")
                with torch.no_grad():
                    origin = z.clone()
                    optimizer.step()
                    update = z - origin
                    accepted = False
                    for retry in range(int(cfg["backtracks"])):
                        offset = (origin + update * 0.5 ** retry - anchor.unsqueeze(1)).clamp(
                            -float(cfg["max_offset"]), float(cfg["max_offset"])
                        )
                        z.copy_(anchor.unsqueeze(1) + offset)
                        proposal = self.energy(state, z, condition, domains, anchor, perturbations)
                        if torch.isfinite(proposal.energy).all() and (proposal.energy <= baseline.energy).all():
                            accepted = True
                            baseline = proposal
                            break
                    if not accepted:
                        z.copy_(origin)
                        for group in optimizer.param_groups:
                            group["lr"] *= 0.5
                    record(step, accepted)
            return Plan(z.detach(), history, domains.detach())
