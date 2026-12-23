//! ShareGPT v3 loader. Public dataset of real GPT-3.5/4 conversations.
//! Canonical URL: https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered
//!
//! Format: array of `{id, conversations: [{from, value}]}` objects, where
//! `from` is "human" or "gpt" (or "system"). A single conversation has
//! alternating human/gpt turns. We flatten each conversation into a sequence
//! of (prompt, output_tokens) pairs where turn N's prompt is the full
//! history up to and including the Nth human message. This mirrors what a
//! chat client actually sends to a vLLM worker: the entire prior transcript
//! on every turn.

use std::path::Path;

use anyhow::{Context, Result};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct ShareGptConversation {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub conversations: Vec<ShareGptTurn>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ShareGptTurn {
    pub from: String,
    #[serde(default)]
    pub value: String,
}

#[derive(Debug, Clone)]
pub struct ReplayRequest {
    pub conversation_id: String,
    pub turn_idx: usize,
    pub prompt_text: String,
    pub prompt_tokens: Vec<u32>,
    pub output_tokens: usize,
}

const WORDS_PER_TOKEN_DIV: f64 = 0.75;

pub fn load(path: &Path) -> Result<Vec<ShareGptConversation>> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    parse(&bytes)
}

pub fn parse(bytes: &[u8]) -> Result<Vec<ShareGptConversation>> {
    serde_json::from_slice(bytes).context("parse sharegpt json")
}

/// Flatten conversations into per-turn replay requests. For every "human"
/// turn, emits one request whose prompt is the running transcript up to and
/// including that turn, and whose output_tokens is the estimated size of
/// the following "gpt" turn (if any).
pub fn flatten(conversations: &[ShareGptConversation]) -> Vec<ReplayRequest> {
    let mut out = Vec::new();
    for conv in conversations {
        let mut transcript = String::new();
        for (idx, turn) in conv.conversations.iter().enumerate() {
            let role = match turn.from.as_str() {
                "human" => "USER",
                "gpt" | "chatgpt" => "ASSISTANT",
                "system" => "SYSTEM",
                other => other,
            };
            if !transcript.is_empty() {
                transcript.push('\n');
            }
            transcript.push_str(role);
            transcript.push_str(": ");
            transcript.push_str(&turn.value);

            if turn.from == "human" {
                let output_tokens = conv
                    .conversations
                    .get(idx + 1)
                    .filter(|t| t.from == "gpt" || t.from == "chatgpt")
                    .map(|t| estimate_tokens(&t.value))
                    .unwrap_or(32)
                    .max(1);
                let prompt_tokens = tokenize(&transcript);
                if !prompt_tokens.is_empty() {
                    out.push(ReplayRequest {
                        conversation_id: conv.id.clone(),
                        turn_idx: idx,
                        prompt_text: transcript.clone(),
                        prompt_tokens,
                        output_tokens,
                    });
                }
            }
        }
    }
    out
}

/// Word-hash tokenizer. Not a real BPE: deterministic hash of each
/// whitespace-separated word into a u32. Preserves prefix equality: two
/// strings with the same leading words produce the same leading u32s,
/// which is all the radix tree needs. The same scheme is used in server.rs.
pub fn tokenize(text: &str) -> Vec<u32> {
    text.split_whitespace().map(hash_word).collect()
}

fn hash_word(w: &str) -> u32 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    w.hash(&mut h);
    (h.finish() & 0xFFFF_FFFF) as u32
}

/// Rough token estimate: 1 token per ~0.75 words. Matches the OpenAI /
/// Llama tokenizer ratios closely enough for queueing simulation.
pub fn estimate_tokens(text: &str) -> usize {
    let words = text.split_whitespace().count() as f64;
    (words / WORDS_PER_TOKEN_DIV).ceil() as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sharegpt_sample() {
        let s = r#"[
            {"id": "a", "conversations": [
                {"from": "human", "value": "hi"},
                {"from": "gpt", "value": "hello there friend"}
            ]}
        ]"#;
        let c = parse(s.as_bytes()).unwrap();
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].conversations.len(), 2);
    }

    #[test]
    fn flatten_emits_one_request_per_human_turn() {
        let convs = vec![ShareGptConversation {
            id: "a".into(),
            conversations: vec![
                ShareGptTurn {
                    from: "human".into(),
                    value: "turn one".into(),
                },
                ShareGptTurn {
                    from: "gpt".into(),
                    value: "reply one".into(),
                },
                ShareGptTurn {
                    from: "human".into(),
                    value: "turn two".into(),
                },
                ShareGptTurn {
                    from: "gpt".into(),
                    value: "reply two".into(),
                },
            ],
        }];
        let r = flatten(&convs);
        assert_eq!(r.len(), 2);
        assert!(r[1].prompt_tokens.len() > r[0].prompt_tokens.len());
    }

    #[test]
    fn flatten_prompt_prefix_grows_monotonically() {
        let convs = vec![ShareGptConversation {
            id: "a".into(),
            conversations: vec![
                ShareGptTurn {
                    from: "human".into(),
                    value: "first".into(),
                },
                ShareGptTurn {
                    from: "gpt".into(),
                    value: "r1".into(),
                },
                ShareGptTurn {
                    from: "human".into(),
                    value: "second".into(),
                },
            ],
        }];
        let r = flatten(&convs);
        let short = &r[0].prompt_tokens;
        let long = &r[1].prompt_tokens;
        assert_eq!(&long[..short.len()], short.as_slice());
    }

    #[test]
    fn tokenize_is_deterministic_and_prefix_stable() {
        let a = tokenize("hello world");
        let b = tokenize("hello world again");
        assert_eq!(&b[..a.len()], a.as_slice());
    }

    #[test]
    fn estimate_tokens_rounds_up() {
        assert_eq!(estimate_tokens("one two three"), 4);
        assert_eq!(estimate_tokens(""), 0);
    }

    #[test]
    fn flatten_skips_conversations_with_no_human_turns() {
        let convs = vec![ShareGptConversation {
            id: "a".into(),
            conversations: vec![ShareGptTurn {
                from: "gpt".into(),
                value: "orphan".into(),
            }],
        }];
        assert!(flatten(&convs).is_empty());
    }
}
