"""CPU integration tests with local checkpoints and all five source formats."""
import csv
import io
import json
from pathlib import Path
import tarfile
import sys
import zipfile

import av
import numpy as np
from PIL import Image
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import (
    Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig, PreTrainedTokenizerFast,
    VJEPA2Config, VJEPA2Model,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.preprocess_traces import DOMAINS, FeatureCache, preprocess
from data.unified_dataset import UnifiedDataset, WeightedDomainSampler, collate_fn
from eval.evaluate_ideation import evaluate
from ideate import IdeationEngine, payload
from models.conditioner import FrozenLanguageModel
from models.energy_field import IDEA_SLOTS, JEPAJobsWorldModel, load_vjepa
from models.translator import FrozenTranslator, LatentToSoftPrompt, RoundTripConsistencyLoss


@pytest.fixture(scope="session", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def local_models(tmp_path_factory):
    root = tmp_path_factory.mktemp("checkpoints")
    torch.manual_seed(901)
    words = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "action", "scene", "game", "design", "plan", "one", "the",
             "control", "two", "world", "and", "metrics", "new", "study", "run", "shot", "ready", "step"]
    tokens = Tokenizer(WordLevel({word: index for index, word in enumerate(words)}, unk_token="[UNK]"))
    tokens.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokens, pad_token="[PAD]", bos_token="[BOS]",
                                       eos_token="[EOS]", unk_token="[UNK]")
    tokenizer.chat_template = "{{ bos_token }} {{ messages[0]['content'] }}{% if add_generation_prompt %} plan{% endif %}"
    language_path = root / "gemma"
    text_cfg = Gemma4TextConfig(vocab_size=len(words), vocab_size_per_layer_input=len(words),
                                hidden_size=24, intermediate_size=40, num_hidden_layers=4,
                                num_attention_heads=2, num_key_value_heads=1, head_dim=12,
                                hidden_size_per_layer_input=4, max_position_embeddings=256,
                                layer_types=["sliding_attention"] * 4,
                                pad_token_id=0, eos_token_id=3, bos_token_id=2, sliding_window=64)
    cfg = Gemma4Config(text_config=text_cfg, vision_config=None, audio_config=None)
    model = Gemma4ForConditionalGeneration(cfg)
    model.generation_config.eos_token_id = 3
    model.save_pretrained(language_path)
    tokenizer.save_pretrained(language_path)
    llm = FrozenLanguageModel.load({"model_id": str(language_path), "max_tokens": 40}, "cpu", torch.float32)

    backbone = VJEPA2Model(VJEPA2Config(
        patch_size=4, crop_size=16, frames_per_clip=8, hidden_size=24, num_attention_heads=2,
        num_hidden_layers=2, pred_hidden_size=24, pred_num_attention_heads=2, pred_num_hidden_layers=2,
    ))
    backbone.save_pretrained(root / "vision")
    backbone = load_vjepa(str(root / "vision"), 24)
    return llm, backbone, root


@pytest.fixture
def world_model(local_models):
    llm, backbone, _ = local_models
    torch.manual_seed(511)
    # Instantiate a new local backbone for each fixture so PEFT never mutates a shared predictor.
    world = JEPAJobsWorldModel(
        VJEPA2Model(backbone.config), llm.hidden_dim,
        {"cross_every": 1, "cross_heads": 2, "bottleneck_dim": 8,
         "lora_rank": 4, "lora_alpha": 8, "lora_dropout": 0.0},
        {"lambda_f": 1.0, "lambda_e": 0.5, "lambda_c": 0.6, "trust_weight": 0.4,
         "instability_weight": 0.1, "epsilon": 0.1, "directions": 2, "max_offset": 1.0,
         "initialization": 0.2, "steps": 5, "lr": 0.07, "backtracks": 8},
    )
    return llm, world


def test_predictor_gradients_and_monotone_plan(world_model):
    llm, world = world_model
    cond = llm.encode(["design game one", "design new world"])
    assert cond.hidden.shape == (2, 3, 24)
    assert not cond.hidden.requires_grad
    z = torch.randn(2, IDEA_SLOTS, 24, requires_grad=True)
    state = torch.randn(2, 24)
    domains = torch.tensor([2, 1])
    anchor = torch.zeros_like(state)
    world.eval()
    pred = world.predict(state, z, cond, domains)
    assert pred.future.shape == (2, IDEA_SLOTS, 24)
    assert pred.logits.shape == (2, IDEA_SLOTS, 2)
    terms = world.energy(state, z, cond, domains, anchor, world.directions(z, 912))
    for value in (terms.friction, terms.empowerment, terms.compression):
        derivative, = torch.autograd.grad(value.sum(), z, retain_graph=True)
        assert derivative.shape == z.shape
        assert torch.isfinite(derivative).all()
        assert derivative.norm() > 1e-7
    result = world.roll_idea_ball(cond, state=state, domains=domains, seed=10)
    energy = torch.tensor([value["energy"] for value in result.history])
    assert result.z.shape == (2, IDEA_SLOTS, 24)
    assert (torch.diff(energy) <= 1e-8).all()
    assert energy[-1] < energy[0] - 1e-5
    assert not any(parameter.grad is not None for parameter in world.parameters())


def test_soft_decoding_and_cycle(world_model):
    llm, world = world_model
    world.eval().requires_grad_(False)
    cond = llm.encode(["design game scene"])
    plan = world.roll_idea_ball(cond, seed=99, steps=2)
    projector = LatentToSoftPrompt(24, 32, llm.embed_dim)
    decoder = FrozenTranslator(llm, 6, 0.9, 8)
    criterion = RoundTripConsistencyLoss(llm, world.condition_action)
    prefix = llm.chat_ids("design game scene")
    soft = projector(plan.z)
    ids, embeds = decoder.assemble(prefix, soft)
    assert soft.shape == (1, IDEA_SLOTS, 24)
    assert embeds.shape == (1, prefix.size(1) + IDEA_SLOTS, 24)
    assert ids.shape == embeds.shape[:2]
    decoded = decoder.generate(prefix, soft)
    assert decoded.text.strip()
    assert decoded.ids.shape[1] <= 6
    metrics = criterion(decoder, [prefix], soft, plan.z, 0.1, torch.Generator().manual_seed(31))
    assert 0 <= float(metrics["distance"]) <= 2
    metrics["loss"].backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in projector.parameters())
    assert sum(float(parameter.grad.norm()) for parameter in projector.parameters()) > 0
    assert not any(parameter.grad is not None for parameter in llm.owner.parameters())
    assert not any(parameter.grad is not None for parameter in world.parameters())


def record_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def make_video(path):
    with av.open(str(path), "w") as output:
        stream = output.add_stream("mpeg4", rate=8)
        stream.width, stream.height = 16, 16
        stream.pix_fmt = "yuv420p"
        for index in range(5):
            array = np.full((16, 16, 3), 20 * index, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


def mock_sources(raw):
    for domain in DOMAINS:
        (raw / domain).mkdir(parents=True)
    text = io.StringIO()
    writer = csv.writer(text)
    writer.writerow(("user_id", "video_id", "time_ms", "play_time_ms", "duration_ms", "is_click", "long_view"))
    for user in range(35):
        for index in range(3):
            writer.writerow((user, user * 10 + index, 1000 * index, 400 * index, 800, int(index > 0), int(index > 1)))
    content = text.getvalue().encode()
    with tarfile.open(raw / "kuairand" / "pure.tar.gz", "w:gz") as archive:
        entry = tarfile.TarInfo("Pure/data/log_random_small.csv")
        entry.size = len(content)
        archive.addfile(entry, io.BytesIO(content))

    traces = []
    for user in range(16):
        identifier = f"toy-{user}"
        traces.append(identifier)
        steps = []
        for step in range(3):
            save_as = f"img/{identifier}/image_{step}.webp"
            path = raw / "holo4" / save_as
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (16, 16), (step * 30, 100, 140)).save(path)
            steps.append({"image": save_as, "calls": [{"name": "click", "args": {"x": step}}]})
        record_json(raw / "holo4" / "data" / "t" / f"{identifier}.json",
                    {"id": identifier, "benchmark": "OSWorld", "task": str(user), "duration_s": 9,
                     "success": bool(user % 2), "steps": steps})
    video_path = raw / "gamefactory" / "local.mp4"
    make_video(video_path)
    actions = {index: {"ws": 1, "ad": 0, "scs": 0, "pitch": 0, "yaw": 0,
                       "pitch_delta": 0, "yaw_delta": 0, "pos": [0, index * 0.1, 0]}
               for index in range(5)}
    with zipfile.ZipFile(raw / "gamefactory" / "sample-10.zip", "w") as archive:
        for index in (186, 187, 188, 189, 190, 1, 2, 3, 4, 5):
            stem = f"sample-10/seed_{index}_part_{index}"
            archive.write(video_path, stem + ".mp4")
            archive.writestr(stem + ".json", json.dumps({"actions": actions}))

    messages = [{"role": "assistant", "tool_calls": [{"function": {"name": "test", "arguments": "{}"}}]},
                {"role": "tool", "content": "exit code: 0\n5 passed"}]
    with (raw / "swe" / "swe.jsonl").open("w", encoding="utf-8") as stream:
        for index in range(32):
            stream.write(json.dumps({"trajectory_id": f"&{index}", "resolved": 1, "messages": messages}) + "\n")
    config = {name: 0.2 for name in ("batch_size", "learning_rate", "momentum", "weight_decay", "num_layers",
                                    "max_units", "max_dropout")}
    curves = {"epoch": [0, 1, 2], "Train/loss": [2.0, 1.0, 0.8],
              "Train/val_cross_entropy": [3.0, 2.0, 1.2], "Train/lr": [0.1, 0.1, 0.1], "time": [0, 1, 2]}
    with zipfile.ZipFile(raw / "lcbench" / "curves.zip", "w") as archive:
        dataset = {str(index): {"config": config, "log": curves} for index in range(34)}
        archive.writestr("curves.json", json.dumps({"sample": dataset}))
    record_json(raw / "sources.json", {
        "kuairand": {"file": "pure.tar.gz"},
        "holo4": {"ids": traces, "screenshot_limit": 3},
        "gamefactory": {"files": ["sample-10.zip"]},
        "swe": {"files": ["swe.jsonl"]},
        "lcbench": {"file": "curves.zip"},
    })


def test_five_preprocessors_parquet_and_weighted_loader(tmp_path, world_model):
    llm, world = world_model
    raw = tmp_path / "raw"
    mock_sources(raw)
    cache_path = tmp_path / "parquet"

    def local_image_features(images):
        images_as_array = np.stack([np.asarray(image).mean(axis=(0, 1)) / 255 for image in images])
        return torch.from_numpy(images_as_array).float().repeat(1, 8)

    cache = FeatureCache("local-smoke", 24, vision_batch=3, vision_encoder=local_image_features)
    manifest = preprocess(raw, cache_path, "mvp", cache, DOMAINS, 17, None, None, 1)
    assert set(manifest["domains"]) == set(DOMAINS)
    assert manifest["domains"]["gamefactory"]["counts"]["validation"] == 3
    assert preprocess(raw, cache_path, "mvp", cache, DOMAINS, 17, None, None, 1) == manifest
    dataset = UnifiedDataset(cache_path, "train", expected_dim=24)
    validation = UnifiedDataset(cache_path, "validation", expected_dim=24)
    assert len(dataset) > len(validation) > 0
    sampler = WeightedDomainSampler(dataset, 120, 917)
    first = list(sampler)
    assert list(sampler) == first
    sampler.set_epoch(1)
    assert list(sampler) != first
    batch = collate_fn([dataset[start] for start, _ in dataset.domain_ranges.values()])
    assert batch["state_vec"].shape == (5, 24)
    assert batch["retention_target_mask"].tolist() == [True, True, False, True, True]
    cond = llm.encode(batch["domain_prompt"])
    loss = world(batch["state_vec"], batch["action_vec"], batch["next_state_vec"], batch["friction_target"],
                 batch["friction_target_mask"], batch["retention_target"], batch["retention_target_mask"],
                 cond, batch["domain_id"])["loss"]
    loss.backward()
    assert torch.isfinite(loss)
    assert all(parameter.grad is not None for name, parameter in world.named_parameters() if "lora_" in name)
    assert not any(parameter.grad is not None for name, parameter in world.named_parameters() if "base_layer" in name)


def test_cli_engine_blind_results_and_evaluation(world_model):
    llm, world = world_model
    world.eval().requires_grad_(False)
    world.energy_config["steps"] = 1
    world.energy_config["directions"] = 1
    engine = IdeationEngine(llm, world, LatentToSoftPrompt(24, 32, llm.embed_dim).eval(),
                            FrozenTranslator(llm, 4, 1.0, 8))
    result = engine.run("design one game scene", 44, compare_baseline=True)
    blind = payload(result, 44, True, False)
    reveal = payload(result, 44, True, True)
    assert "assignments" not in blind
    assert set(reveal["assignments"].values()) == {"JEPA-JOBS", "Baseline"}
    assert blind["responses"] == reveal["responses"]
    report = evaluate(engine, 44)
    assert report["summary"]["overall"]["cases"] == 8
    assert report["summary"]["overall"]["all_non_increasing"]


def test_qwen4_expanded_hidden_and_embedding_side_channel(local_models):
    from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

    gemma, _, _ = local_models
    tokenizer = gemma.tokenizer
    config = Qwen4MoeTextConfig(
        vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=4, num_attention_heads=2,
        num_key_value_heads=1, head_dim=32, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=32,
        indexer_compress_ratio=2, indexer_budget=16, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=2, moe_intermediate_size=32,
        shared_expert_intermediate_size=32, num_experts=4, num_experts_per_tok=2, hc_count=4, hc_lowrank=8,
        ple_layer_ids=[2], ple_embed_dim=16, heads_per_ngram=2, ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=4, split_ngram_parts=2,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
        pad_token_id=0, bos_token_id=2, eos_token_id=3,
        rope_parameters={"rope_type": "default", "rope_theta": 10000, "mrope_section": [2, 1, 1],
                         "partial_rotary_factor": 0.25},
    )
    owner = Qwen4MoeForCausalLM(config)
    language = FrozenLanguageModel(owner, owner.model, owner.lm_head, tokenizer, "qwen4_moe", 128, 64, [3])
    condition = language.encode(["design plan scene"])
    assert condition.hidden.shape == (1, 3, 128)
    translator = FrozenTranslator(language, 5, 0.8, 8)
    prefix = language.chat_ids("design plan scene")
    soft = torch.rand(1, IDEA_SLOTS, 32, requires_grad=True)
    record = translator.generate(prefix, soft, torch.Generator().manual_seed(8), sample=True)
    log_probability, kl = translator.log_policy(prefix, soft, record, 0.03)
    (log_probability + 0.03 * kl).backward()
    assert record.text
    assert soft.grad is not None and torch.isfinite(soft.grad).all() and soft.grad.norm() > 0
