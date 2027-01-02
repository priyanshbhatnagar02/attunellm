//! Mamba 2 against Hugging Face transformers: the tiny random one of
//! make_mamba2_fixtures.py, whose layers are its mixer and nothing else.

use std::path::PathBuf;

use attunellm_core::{
    Event, Precision, Request, SamplingParams, Scheduler, SchedulerConfig, SeqChunk,
    generate_batch, load_f32,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{Architecture, KvLayout, LayerKind, Llama, LlamaConfig, LlamaWeights};
use attunellm_quant::DequantRegistry;

const TOLERANCE: f32 = 1e-4;
const VOCAB: usize = 96;

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn read(name: &str) -> String {
    std::fs::read_to_string(fixture(name)).unwrap()
}

fn model(layout: KvLayout) -> Llama<CpuBackend> {
    let c = LlamaConfig::from_json(&read("tiny_mamba2/config.json")).unwrap();
    let file = WeightFile::open(fixture("tiny_mamba2/model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
    Llama::with_precision(CpuBackend, c, &weights, layout, Precision::default()).unwrap()
}

/// The prompts, and transformers' answers to them.
fn reference() -> [Vec<Vec<u32>>; 2] {
    let json: serde_json::Value = serde_json::from_str(&read("tiny_mamba2_ref.json")).unwrap();
    ["prompts", "greedy_12"].map(|key| serde_json::from_value(json[key].clone()).unwrap())
}

fn logits(i: usize) -> Vec<f32> {
    let file = WeightFile::open(fixture("tiny_mamba2_ref.safetensors")).unwrap();
    let registry = DequantRegistry::with_defaults();
    load_f32(&file, &registry, &format!("logits_{i}")).unwrap()
}

fn largest_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let pairs = a.iter().zip(b);
    pairs.map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn reads_mamba_2_s_config() {
    let text = read("tiny_mamba2/config.json");
    assert!(text.contains("Infinity"));
    let c = LlamaConfig::from_json(&text).unwrap();
    assert_eq!(c.architecture, Architecture::Mamba2);
    assert_eq!(c.layer_kinds, [LayerKind::Scan; 3]);
    assert!(c.recurrent() && c.attention_layers() == 0 && !c.tie_word_embeddings);
    assert_eq!(c.rms_norm_eps, 1e-5);
    // Mamba-Codestral 7B's.
    let text = r#"{"model_type": "mamba2", "vocab_size": 32768, "hidden_size": 4096, "expand": 2,
        "num_hidden_layers": 64, "num_heads": 128, "head_dim": 64, "state_size": 128, "n_groups": 8,
        "conv_kernel": 4, "layer_norm_epsilon": 1e-05, "tie_word_embeddings": false,
        "norm_before_gate": true, "rms_norm": true, "use_bias": false, "use_conv_bias": true,
        "time_step_limit": [0.0, Infinity], "eos_token_id": 0}"#;
    let c = LlamaConfig::from_json(text).unwrap();
    let m = c.scan.unwrap();
    assert_eq!(
        (m.inner(), m.conv_dim(), m.in_width()),
        (8192, 10_240, 18_560)
    );
    assert_eq!(4 * m.states(), 4 << 20); // bytes a layer
    let limited = text.replace("Infinity", "0.5");
    assert!(LlamaConfig::from_json(&limited).is_err());
}

#[test]
fn python_s_json_is_read_as_json() {
    let text = r#"{"a": [Infinity, -Infinity, NaN], "b \"Infinity": "a NaN\\", "c": NaN}"#;
    let want = r#"{"a": [null, null, null], "b \"Infinity": "a NaN\\", "c": null}"#;
    assert_eq!(attunellm_model::config::plain_json(text), want);
    assert_eq!(attunellm_model::config::plain_json("{}"), "{}");
}

#[test]
fn every_position_s_logits_match_transformers() {
    let [prompts, _] = reference();
    let mut worst = 0.0f32;
    for (i, prompt) in prompts.iter().enumerate() {
        let mut m = model(KvLayout::for_batch(1, 64, 8));
        let want = logits(i);
        for (pos, &token) in prompt.iter().enumerate() {
            let got = m.forward(token, pos).unwrap();
            worst = worst.max(largest_difference(got, &want[pos * VOCAB..][..VOCAB]));
        }
    }
    println!("largest difference {worst:.2e}");
    assert!(worst < TOLERANCE, "{worst}");
}

/// A chunk takes up the state its slot has, and one at position 0 none.
#[test]
fn chunks_give_the_logits_of_the_whole_prompt() {
    let [prompts, _] = reference();
    let (prompt, all) = (&prompts[1], logits(1));
    let n = prompt.len();
    let want = &all[(n - 1) * VOCAB..];
    let pages: Vec<u32> = (0..4).collect();
    let mut m = model(KvLayout::for_batch(2, 64, 8));
    let mut read = |from: usize, to: usize, slot: usize| {
        let chunk = SeqChunk {
            tokens: &prompt[from..to],
            pos: from,
            pages: &pages,
            near: None,
            slot,
            media: None,
            prompt_len: n,
            outs: 1,
        };
        m.step_logits(&[chunk]).unwrap().to_vec()
    };
    assert!(largest_difference(&read(0, n, 1), want) < TOLERANCE);
    for cuts in [[0, 1, 2, n], [0, 9, 12, n]] {
        let last = cuts.windows(2).map(|w| read(w[0], w[1], 0)).last().unwrap();
        assert!(largest_difference(&last, want) < TOLERANCE, "{cuts:?}");
    }
}

#[test]
fn answers_are_transformers_together_and_from_snapshots() {
    let [prompts, greedy] = reference();
    let mut m = model(KvLayout::for_batch(4, 64, 8));
    assert_eq!(generate_batch(&mut m, &prompts, 12, &[]).unwrap(), greedy);
    // A prompt asked again starts from a snapshot of its state.
    let mut config = SchedulerConfig::for_model(&m);
    config.states.as_mut().unwrap().min_tokens = 8;
    let mut s = Scheduler::new(config);
    for round in 0..2 {
        let request = Request {
            id: round,
            prompt: prompts[1].clone(),
            max_new: 12,
            stop: Vec::new(),
            sampling: SamplingParams::default(),
            media: None,
        };
        s.submit(request).unwrap();
        let (mut answer, mut cached) = (Vec::new(), 0);
        while !s.is_idle() {
            for e in s.step(&mut m).unwrap() {
                match e {
                    Event::Token { token, .. } => answer.push(*token),
                    Event::Finished { cached_tokens, .. } => cached = *cached_tokens,
                }
            }
        }
        assert_eq!(answer, greedy[1], "round {round}");
        assert_eq!(cached > 0, round == 1, "round {round}: {cached}");
    }
}
