"""Shared Gold tokenizer contract and Phase 1 backbone defaults."""

PAD, BOS, EOS, MASK = 0, 1, 2, 3
H3_RESOLUTION = 9
HASH_BUCKETS = 30_000
MAX_SEQ_LEN = 512
DT_BUCKETS = 64

GOLD_CONTRACT = {
    "h3_resolution": H3_RESOLUTION,
    "subhash_vocab_size": HASH_BUCKETS,
    "vocab_size": HASH_BUCKETS + 4,
    "max_seq_len": MAX_SEQ_LEN,
    "n_dt_buckets": DT_BUCKETS,
    "calendar_timezone": "UTC",
}

BACKBONE_CONFIG = {
    "vocab_size": GOLD_CONTRACT["vocab_size"],
    "max_seq_len": MAX_SEQ_LEN,
    "n_dt_buckets": DT_BUCKETS,
    "d_model": 768,
    "n_layers": 12,
    "n_heads": 12,
}
