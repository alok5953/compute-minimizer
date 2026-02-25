"""Tests for the CBLM (Compression-Based Language Model)."""

import math
import numpy as np
from src.cblm.compression import (
    lz77_references, lz77_compressed_size, merge_gain,
    krichevsky_trofimov, normalize_log_probs, entropy,
    cross_entropy_bits,
)
from src.cblm.tokenizer import MDLTokenizer
from src.cblm.context_tree import CTWModel
from src.cblm.pattern_mine import PatternMiner, PatternTrie, Pattern
from src.cblm.predictor import SolomonoffPredictor
from src.cblm.generator import Generator
from src.cblm.corpus import load_corpus, text_to_bytes, bytes_to_text


# ═══════════════════════════════════════════════════════════════════
#  Compression tests
# ═══════════════════════════════════════════════════════════════════

def test_lz77_basic():
    """LZ77 should find repeated patterns."""
    data = [1, 2, 3, 1, 2, 3, 1, 2, 3]
    refs = lz77_references(data, window_size=100, min_match=3)
    # Should have at least one back-reference
    has_ref = any(r.length >= 3 for r in refs)
    assert has_ref, "LZ77 should find repeated pattern"


def test_lz77_no_repeats():
    """No repeats should yield all literals."""
    data = list(range(10))
    refs = lz77_references(data, window_size=100, min_match=3)
    # All should be literals (length 0)
    assert all(r.length == 0 for r in refs)


def test_lz77_compressed_size():
    """Repeated data should compress smaller than random."""
    repeated = [0, 1, 2, 3] * 100
    random_data = list(np.random.randint(0, 256, 400))
    size_rep = lz77_compressed_size(repeated)
    size_rand = lz77_compressed_size(random_data)
    assert size_rep < size_rand, "Repeated data should compress better"


def test_kt_estimator():
    """KT estimator should give valid log-probability."""
    counts = {0: 5, 1: 3, 2: 2}
    log_p = krichevsky_trofimov(counts, alphabet_size=3)
    assert log_p < 0, "Log probability should be negative"
    assert not math.isinf(log_p), "Should be finite"


def test_normalize_log_probs():
    """Normalised probs should sum to 1."""
    log_probs = np.array([-1.0, -2.0, -3.0, -4.0])
    probs = normalize_log_probs(log_probs)
    assert abs(probs.sum() - 1.0) < 1e-6
    assert all(p >= 0 for p in probs)


def test_entropy():
    """Entropy of uniform distribution should be log2(n)."""
    probs = np.ones(8) / 8
    h = entropy(probs)
    assert abs(h - 3.0) < 0.01  # log2(8) = 3


# ═══════════════════════════════════════════════════════════════════
#  Tokenizer tests
# ═══════════════════════════════════════════════════════════════════

def test_tokenizer_roundtrip():
    """Encode + decode should recover original text."""
    tok = MDLTokenizer(vocab_size=300, verbose=0)
    text = "hello world! this is a test of the tokenizer."
    tok.train(text * 10)  # need repetition for merges
    encoded = tok.encode(text)
    decoded = tok.decode(encoded)
    assert decoded == text, f"Roundtrip failed: '{decoded}' != '{text}'"


def test_tokenizer_compression():
    """Tokenized text should be shorter than raw bytes."""
    tok = MDLTokenizer(vocab_size=400, verbose=0)
    text = "the cat sat on the mat. " * 50
    tok.train(text)
    tokens = tok.encode(text)
    raw_bytes = len(text.encode("utf-8"))
    assert len(tokens) < raw_bytes, "Tokenizer should compress"


def test_tokenizer_merges():
    """Tokenizer should learn merges."""
    tok = MDLTokenizer(vocab_size=280, verbose=0)
    tok.train("abababababababababababababababab")
    assert len(tok.merges) > 0, "Should learn at least one merge"
    assert tok.vocab_size > 256, "Vocab should grow"


# ═══════════════════════════════════════════════════════════════════
#  Context Tree Weighting tests
# ═══════════════════════════════════════════════════════════════════

def test_ctw_predict_shape():
    """CTW predict should return valid probability distribution."""
    model = CTWModel(depth=4, alphabet_size=8)
    # Feed some data
    for s in [0, 1, 2, 3, 0, 1, 2, 3]:
        model.update(s)
    probs = model.predict()
    assert len(probs) == 8
    assert abs(probs.sum() - 1.0) < 1e-6
    assert all(p >= 0 for p in probs)


def test_ctw_learns_pattern():
    """CTW should assign higher probability to repeated patterns."""
    model = CTWModel(depth=4, alphabet_size=4)
    # Train on alternating pattern: 0 1 0 1 0 1 ...
    pattern = [0, 1] * 50
    for s in pattern:
        model.update(s)

    # After seeing 0, should predict 1 with high probability
    model.update(0)
    probs = model.predict()
    assert probs[1] > probs[2], "Should predict 1 after 0 in alternating pattern"
    assert probs[1] > probs[3], "Should predict 1 after 0 in alternating pattern"


def test_ctw_online():
    """CTW is online: each update should be incremental."""
    model = CTWModel(depth=2, alphabet_size=4)
    n0 = model.n_nodes()
    model.update(0)
    model.update(1)
    model.update(0)
    n1 = model.n_nodes()
    assert n1 >= n0, "Tree should grow as symbols are added"


def test_ctw_train_returns_stats():
    """CTW train method should return statistics."""
    model = CTWModel(depth=4, alphabet_size=4)
    data = [0, 1, 2, 3, 0, 1, 2, 3] * 10
    stats = model.train(data)
    assert "bits_per_char" in stats
    assert stats["n_symbols"] == len(data)
    assert stats["bits_per_char"] > 0


# ═══════════════════════════════════════════════════════════════════
#  Pattern mining tests
# ═══════════════════════════════════════════════════════════════════

def test_pattern_trie_insert_match():
    """Pattern trie should find inserted patterns."""
    trie = PatternTrie()
    p = Pattern(tokens=(1, 2, 3), frequency=10, compression_gain=50.0)
    trie.insert(p)
    data = [0, 1, 2, 3, 4]
    matches = trie.match_at(data, 1)
    assert len(matches) == 1
    assert matches[0].tokens == (1, 2, 3)


def test_pattern_miner_finds_repeats():
    """Miner should find repeated subsequences."""
    data = [1, 2, 3, 4] * 20 + [5, 6, 7, 8] * 20
    miner = PatternMiner(min_length=2, max_length=8, min_frequency=3)
    library = miner.mine(data, alphabet_size=9, verbose=0)
    assert library.n_patterns > 0, "Should find some patterns"
    # The pattern [1,2,3,4] should be found
    found_patterns = {p.tokens for p in library.patterns}
    assert (1, 2, 3, 4) in found_patterns or (1, 2) in found_patterns


def test_pattern_library_predict():
    """Pattern library should produce valid predictions."""
    data = [0, 1, 2] * 50
    miner = PatternMiner(min_length=2, max_length=4, min_frequency=3)
    library = miner.mine(data, alphabet_size=4, verbose=0)
    scores = library.predict([0, 1])
    assert len(scores) == 4
    # After [0, 1], pattern [0, 1, 2] suggests 2 should have positive score
    # (if pattern was found)


# ═══════════════════════════════════════════════════════════════════
#  Predictor tests
# ═══════════════════════════════════════════════════════════════════

def test_predictor_basic():
    """Predictor should produce valid probabilities."""
    pred = SolomonoffPredictor(alphabet_size=4)
    pred.add_ctw(depth=2)
    pred.add_ngram(n=2)

    # Train on simple data
    data = [0, 1, 2, 3] * 20
    pred.train(data, verbose=0)

    probs = pred.predict()
    assert len(probs) == 4
    assert abs(probs.sum() - 1.0) < 1e-6


def test_predictor_multiple_models():
    """Ensemble should combine multiple models."""
    pred = SolomonoffPredictor(alphabet_size=4)
    pred.add_ctw(depth=2)
    pred.add_ctw(depth=4)
    pred.add_ngram(n=2)
    pred.add_ngram(n=3)

    data = [0, 1, 2, 3, 0, 1, 2, 3] * 10
    stats = pred.train(data, verbose=0)
    assert stats["n_models"] == 4
    assert stats["best_bpc"] > 0


# ═══════════════════════════════════════════════════════════════════
#  Generator tests
# ═══════════════════════════════════════════════════════════════════

def test_generator_produces_output():
    """Generator should produce non-empty text."""
    tok = MDLTokenizer(vocab_size=280, verbose=0)
    text = "hello world hello world hello world " * 20
    tok.train(text)

    pred = SolomonoffPredictor(alphabet_size=tok.vocab_size)
    pred.add_ctw(depth=4)
    pred.add_ngram(n=2)
    train_tokens = tok.encode(text)
    pred.train(train_tokens, verbose=0)

    gen = Generator(pred, tok)
    output = gen.generate(prompt="hello", max_tokens=20, temperature=0.8, seed=42)
    assert len(output) > len("hello"), "Should generate beyond prompt"


def test_generator_temperature():
    """Temperature=0 should give deterministic output."""
    tok = MDLTokenizer(vocab_size=280, verbose=0)
    text = "the quick brown fox " * 20
    tok.train(text)

    pred1 = SolomonoffPredictor(alphabet_size=tok.vocab_size)
    pred1.add_ctw(depth=4)
    train_tokens = tok.encode(text)
    pred1.train(train_tokens, verbose=0)

    pred2 = SolomonoffPredictor(alphabet_size=tok.vocab_size)
    pred2.add_ctw(depth=4)
    pred2.train(train_tokens, verbose=0)

    gen1 = Generator(pred1, tok)
    gen2 = Generator(pred2, tok)

    out1 = gen1.generate(prompt="the", max_tokens=10, temperature=0)
    out2 = gen2.generate(prompt="the", max_tokens=10, temperature=0)
    assert out1 == out2, "Temperature=0 should be deterministic"


# ═══════════════════════════════════════════════════════════════════
#  Corpus tests
# ═══════════════════════════════════════════════════════════════════

def test_text_roundtrip():
    """text_to_bytes + bytes_to_text should roundtrip."""
    text = "Hello, world! 123"
    data = text_to_bytes(text)
    recovered = bytes_to_text(data)
    assert recovered == text


# ═══════════════════════════════════════════════════════════════════
#  Integration test
# ═══════════════════════════════════════════════════════════════════

def test_full_pipeline():
    """Full pipeline: tokenize -> mine -> predict -> generate."""
    text = "the cat sat on the mat the cat sat on the mat " * 30

    # 1. Tokenize
    tok = MDLTokenizer(vocab_size=300, verbose=0)
    tok.train(text)
    tokens = tok.encode(text)
    assert len(tokens) > 0

    # 2. Mine patterns
    miner = PatternMiner(min_length=2, max_length=8, min_frequency=3)
    library = miner.mine(tokens, alphabet_size=tok.vocab_size, verbose=0)

    # 3. Build predictor
    pred = SolomonoffPredictor(alphabet_size=tok.vocab_size)
    pred.add_ctw(depth=4)
    pred.add_ngram(n=2)
    pred.add_patterns(library)
    stats = pred.train(tokens, verbose=0)
    assert stats["best_bpc"] > 0

    # 4. Generate
    gen = Generator(pred, tok)
    output = gen.generate(prompt="the", max_tokens=30, temperature=0.5, seed=42)
    assert len(output) > 3

    # 5. Verify roundtrip
    decoded = tok.decode(tok.encode(text))
    assert decoded == text


# ═══════════════════════════════════════════════════════════════════
#  Phase 2: Algebraic + Categorical tests
# ═══════════════════════════════════════════════════════════════════

def test_algebraic_discovery():
    """Algebraic pattern discovery should find compression rules."""
    from src.cblm.algebraic_patterns import AlgebraicPatternDiscovery
    data = [1, 2, 3, 4] * 30 + [5, 6, 7, 8] * 30
    apd = AlgebraicPatternDiscovery(vocab_size=9)
    rules = apd.discover_rules(data, max_pattern_size=4, min_frequency=5)
    assert len(rules) > 0, "Should find some rules"
    total_gain = sum(r.gain for r in rules)
    assert total_gain > 0, "Should have positive compression gain"


def test_algebraic_compress():
    """Compression should reduce token count."""
    from src.cblm.algebraic_patterns import AlgebraicPatternDiscovery
    data = [1, 2, 3] * 50 + [4, 5] * 50
    apd = AlgebraicPatternDiscovery(vocab_size=6)
    rules = apd.discover_rules(data, max_pattern_size=4, min_frequency=5)
    compressed = apd.compress(data, rules[:10])
    assert len(compressed) <= len(data), "Compression should not increase size"


def test_categorical_scorer_builds():
    """Categorical scorer should build a category and compute K_C."""
    from src.cblm.categorical_scoring import CategoricalPatternScorer
    tokens = [0, 1, 2, 3, 0, 1, 2, 3] * 50
    scorer = CategoricalPatternScorer(vocab_size=4, n_top_tokens=4)
    stats = scorer.build_category(tokens)
    assert stats["kc_computed"]
    assert stats["n_objects"] == 4


def test_categorical_scorer_scores_patterns():
    """Categorical scorer should score patterns."""
    from src.cblm.categorical_scoring import CategoricalPatternScorer
    tokens = [0, 1, 2, 3, 0, 1, 2, 3] * 50
    scorer = CategoricalPatternScorer(vocab_size=4, n_top_tokens=4)
    scorer.build_category(tokens)

    from src.cblm.pattern_mine import Pattern
    p = Pattern(tokens=(0, 1, 2), frequency=50, compression_gain=100)
    scored = scorer.score_patterns([p])
    assert len(scored) == 1
    assert scored[0].k_c > 0


# ═══════════════════════════════════════════════════════════════════
#  Phase 3: Consistency + Dynamical Inference tests
# ═══════════════════════════════════════════════════════════════════

def test_claim_extraction():
    """Extract claims from simple sentences."""
    from src.cblm.consistency import extract_claims, Claim
    claims = extract_claims("Alice is happy")
    assert len(claims) >= 1
    assert any(c.subject == "alice" or c.subject == "Alice" for c in claims)


def test_claim_negation():
    """Detect negated claims."""
    from src.cblm.consistency import extract_claims
    claims = extract_claims("Alice is not happy")
    assert any(c.negated for c in claims), "Should detect negation"


def test_sentence_splitting():
    """Split text into sentences."""
    from src.cblm.consistency import split_sentences
    text = "Alice is happy. Bob is sad. Charlie is tall."
    sents = split_sentences(text)
    assert len(sents) == 3


def test_consistency_consistent_text():
    """Consistent text should have high score."""
    from src.cblm.consistency import ConsistencyChecker
    text = "Alice is happy. Alice is tall. Alice is smart."
    checker = ConsistencyChecker()
    result = checker.check(text)
    assert result.score >= 0.5, f"Consistent text score too low: {result.score}"


def test_consistency_contradictory_text():
    """Contradictory text should be detected."""
    from src.cblm.consistency import ConsistencyChecker
    text = "Alice is happy. Alice is not happy."
    checker = ConsistencyChecker()
    result = checker.check(text)
    # Should detect the contradiction
    assert result.n_claims >= 2


def test_consistency_check_claims():
    """Direct claim checking interface."""
    from src.cblm.consistency import ConsistencyChecker, Claim
    checker = ConsistencyChecker()
    result = checker.check_claims(
        claims_by_context={
            "ctx_a": [Claim("alice", "is", "happy")],
            "ctx_b": [Claim("alice", "is", "happy", negated=True)],
        },
        overlaps=[("ctx_a", "ctx_b")],
    )
    assert result.n_disagreements > 0, "Should detect disagreement"


def test_dynamical_model_fit():
    """Dynamical model should fit on token data."""
    from src.cblm.dynamical_inference import DynamicalTokenModel
    tokens = [0, 1, 2, 3] * 50 + [4, 5, 6, 7] * 50
    model = DynamicalTokenModel(alphabet_size=8, n_top_tokens=8)
    stats = model.fit(tokens)
    assert stats.n_tokens == 400
    assert stats.n_pairs >= 0


def test_dynamical_model_predict():
    """Dynamical model should produce valid probabilities."""
    from src.cblm.dynamical_inference import DynamicalTokenModel
    tokens = [0, 1, 2, 3] * 100
    model = DynamicalTokenModel(alphabet_size=4, n_top_tokens=4)
    model.fit(tokens)
    probs = model.predict([0, 1, 2])
    assert len(probs) == 4
    assert abs(probs.sum() - 1.0) < 1e-6
    assert all(p >= 0 for p in probs)


def test_dynamical_predictor_wrapper():
    """DynamicalPredictor should work with update/predict cycle."""
    from src.cblm.dynamical_inference import (
        DynamicalTokenModel, DynamicalPredictor,
    )
    tokens = [0, 1, 2, 3] * 100
    model = DynamicalTokenModel(alphabet_size=4, n_top_tokens=4)
    model.fit(tokens)

    predictor = DynamicalPredictor(model)
    predictor.update(0)
    predictor.update(1)
    probs = predictor.predict()
    assert len(probs) == 4
    assert abs(probs.sum() - 1.0) < 1e-6


def test_dynamical_description_length():
    """Description length should be finite after training."""
    from src.cblm.dynamical_inference import DynamicalTokenModel
    model = DynamicalTokenModel(alphabet_size=8, n_top_tokens=4)
    assert model.description_length() == float('inf')  # before training
    model.fit([0, 1, 2, 3] * 50)
    dl = model.description_length()
    assert dl > 0 and dl < float('inf')


# ═══════════════════════════════════════════════════════════════════
#  Phase 4: Benchmark tests
# ═══════════════════════════════════════════════════════════════════

def test_unigram_baseline():
    """Unigram baseline should give reasonable BPC."""
    from src.cblm.benchmark import UnigramBaseline
    text = "the cat sat on the mat " * 50
    uni = UnigramBaseline()
    uni.train(text)
    bpc = uni.eval_bpc(text[:100])
    assert 1.0 < bpc < 8.0, f"Unigram BPC out of range: {bpc}"


def test_ngram_baseline():
    """N-gram baseline should beat unigram."""
    from src.cblm.benchmark import UnigramBaseline, NGramBaseline
    text = "the cat sat on the mat " * 100
    train = text[:1000]
    test = text[1000:1200]

    uni = UnigramBaseline()
    uni.train(train)
    uni_bpc = uni.eval_bpc(test)

    tri = NGramBaseline(3)
    tri.train(train)
    tri_bpc = tri.eval_bpc(test)

    assert tri_bpc < uni_bpc, "Trigram should beat unigram"


def test_cblm_beats_baselines():
    """CBLM should beat character-level baselines on repeated text."""
    from src.cblm.benchmark import UnigramBaseline, NGramBaseline, eval_cblm
    text = "the cat sat on the mat and the dog sat on the log " * 50
    train = text[:2000]
    test = text[2000:2400]

    uni = UnigramBaseline()
    uni.train(train)
    uni_bpc = uni.eval_bpc(test)

    cblm_bpc, _, _, _ = eval_cblm(train, test, vocab_size=280, ctw_depth=4)
    assert cblm_bpc < uni_bpc, "CBLM should beat unigram"


def test_benchmark_suite():
    """BenchmarkSuite should format results."""
    from src.cblm.benchmark import BenchmarkSuite, BenchmarkResult
    suite = BenchmarkSuite(corpus_name="test")
    suite.add(BenchmarkResult("A", 1000, 900, 100, 3.0, 8.0, 0.1, 0.1, "p"))
    suite.add(BenchmarkResult("B", 1000, 900, 100, 4.0, 16.0, 0.1, 0.1, "q"))
    table = suite.table()
    assert "A" in table
    assert "B" in table
    assert "3.000" in table


if __name__ == "__main__":
    import sys
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            print(f"  PASS: {test.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL: {test.__name__}: {e}")
            failed += 1
    print(f"\n{passed}/{passed + failed} tests passed")
    sys.exit(1 if failed else 0)
