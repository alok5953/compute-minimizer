"""
Tests for the CBLM AI modules: knowledge base, training pipeline,
and conversation engine.
"""

import os
import sys
import pickle
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.cblm.knowledge import KnowledgeBase, Passage, RetrievalResult
from src.cblm.train_pipeline import (
    TrainingPipeline, TrainingConfig, TrainedModel,
)
from src.cblm.conversation import ConversationEngine


# ===================================================================
#  Knowledge Base Tests
# ===================================================================

class TestKnowledgeBase:
    """Tests for the KnowledgeBase class."""

    def test_add_text(self):
        """Adding text should create passages."""
        kb = KnowledgeBase(chunk_size=100, chunk_overlap=20)
        text = "Alice was beginning to get very tired of sitting by her sister on the bank. " * 10
        n = kb.add_text(text, source="test")
        assert n > 0
        assert kb.n_passages == n

    def test_chunking_with_overlap(self):
        """Chunks should overlap."""
        kb = KnowledgeBase(chunk_size=100, chunk_overlap=30)
        text = "A" * 250
        kb.add_text(text, source="test")
        # With 100-char chunks and 30 overlap, we expect ~3-4 chunks
        assert kb.n_passages >= 2

    def test_build_index(self):
        """Index should compute IDF and TF-IDF vectors."""
        kb = KnowledgeBase(chunk_size=100, chunk_overlap=20)
        kb.add_text(
            "Alice fell down the rabbit hole into Wonderland. " * 5,
            source="alice"
        )
        kb.add_text(
            "Sherlock Holmes examined the crime scene carefully. " * 5,
            source="sherlock"
        )
        kb.build_index()
        assert kb.n_terms > 0
        # At least some passages should have TF-IDF vectors
        assert any(p.tfidf for p in kb.passages)

    def test_tfidf_retrieval(self):
        """Retrieval should return relevant passages."""
        kb = KnowledgeBase(chunk_size=200, chunk_overlap=50)
        kb.add_text(
            "Alice fell down the rabbit hole into a strange wonderland. "
            "She met the Cheshire Cat who could disappear. "
            "The Queen of Hearts played croquet with flamingos. " * 3,
            source="alice"
        )
        kb.add_text(
            "Sherlock Holmes lived at Baker Street in London. "
            "He used deduction to solve mysteries. "
            "Dr Watson was his loyal companion and friend. " * 3,
            source="sherlock"
        )
        kb.build_index()

        # Query about Alice should retrieve Alice passages
        results = kb.retrieve("rabbit hole wonderland", top_k=3)
        assert len(results.passages) > 0
        assert results.passages[0].source == "alice"

        # Query about Holmes should retrieve Holmes passages
        results = kb.retrieve("detective Baker Street", top_k=3)
        assert len(results.passages) > 0
        assert results.passages[0].source == "sherlock"

    def test_tfidf_ranking(self):
        """More relevant passages should rank higher."""
        kb = KnowledgeBase(chunk_size=200, chunk_overlap=50)
        kb.add_text("The cat sat on the mat. " * 10, source="cat")
        kb.add_text("The dog ran in the park. " * 10, source="dog")
        kb.build_index()

        results = kb.retrieve("cat mat", top_k=5)
        assert len(results.passages) > 0
        # Scores should be in descending order
        for i in range(len(results.scores) - 1):
            assert results.scores[i] >= results.scores[i + 1]

    def test_empty_query(self):
        """Empty query should return empty results."""
        kb = KnowledgeBase()
        kb.add_text("Some text here.", source="test")
        kb.build_index()
        results = kb.retrieve("", top_k=5)
        assert len(results.passages) == 0

    def test_summary(self):
        """Summary should return a string."""
        kb = KnowledgeBase()
        kb.add_text("Test text. " * 20, source="test")
        kb.build_index()
        s = kb.summary()
        assert "passages" in s
        assert "terms" in s

    def test_sources(self):
        """Sources should track where text came from."""
        kb = KnowledgeBase(chunk_size=100, chunk_overlap=20)
        kb.add_text("Text one. " * 20, source="source_a")
        kb.add_text("Text two. " * 20, source="source_b")
        sources = kb.sources()
        assert "source_a" in sources
        assert "source_b" in sources

    def test_pickle_serialization(self):
        """Knowledge base should be pickle-serializable."""
        kb = KnowledgeBase(chunk_size=100, chunk_overlap=20)
        kb.add_text("Alice in Wonderland text. " * 20, source="test")
        kb.build_index()

        data = pickle.dumps(kb)
        kb2 = pickle.loads(data)
        assert kb2.n_passages == kb.n_passages
        assert kb2.n_terms == kb.n_terms


# ===================================================================
#  Training Pipeline Tests
# ===================================================================

class TestTrainingPipeline:
    """Tests for TrainingPipeline."""

    def test_config_defaults(self):
        """Config should have reasonable defaults."""
        config = TrainingConfig()
        assert config.vocab_size == 1000
        assert config.ctw_depth == 8
        assert config.ngrams == [2, 3, 4]

    def test_small_train(self):
        """Should be able to train on a small corpus."""
        # Create a temporary corpus file
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False
        ) as f:
            f.write("Alice was beginning to get very tired of sitting by "
                    "her sister on the bank, and of having nothing to do. "
                    "Once or twice she had peeped into the book her sister "
                    "was reading, but it had no pictures or conversations "
                    "in it. " * 50)
            temp_path = f.name

        try:
            config = TrainingConfig(
                corpus_paths=[temp_path],
                vocab_size=100,
                ctw_depth=4,
                ngrams=[2, 3],
                max_patterns=50,
                tokenizer_sample_chars=5000,
                pattern_sample_tokens=5000,
            )
            pipeline = TrainingPipeline(config)
            model = pipeline.train(verbose=0)

            assert isinstance(model, TrainedModel)
            assert model.tokenizer.vocab_size > 0
            assert len(model.predictor.models) > 0
            assert model.knowledge_base.n_passages > 0
        finally:
            os.unlink(temp_path)

    def test_checkpoint_roundtrip(self):
        """Save and load should preserve model state."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False
        ) as f:
            f.write("Test corpus text for checkpoint roundtrip. " * 100)
            temp_corpus = f.name

        with tempfile.NamedTemporaryFile(
            suffix=".pkl", delete=False
        ) as f:
            temp_ckpt = f.name

        try:
            config = TrainingConfig(
                corpus_paths=[temp_corpus],
                vocab_size=80,
                ctw_depth=3,
                ngrams=[2],
                max_patterns=20,
                tokenizer_sample_chars=2000,
                pattern_sample_tokens=2000,
            )
            pipeline = TrainingPipeline(config)
            model = pipeline.train(verbose=0)

            # Save
            pipeline.save_checkpoint(model, temp_ckpt)
            assert os.path.exists(temp_ckpt)

            # Load
            loaded = pipeline.load_checkpoint(temp_ckpt)
            assert isinstance(loaded, TrainedModel)
            assert loaded.tokenizer.vocab_size == model.tokenizer.vocab_size
            assert loaded.knowledge_base.n_passages == model.knowledge_base.n_passages
        finally:
            os.unlink(temp_corpus)
            os.unlink(temp_ckpt)


# ===================================================================
#  Conversation Engine Tests
# ===================================================================

class TestConversationEngine:
    """Tests for ConversationEngine."""

    @staticmethod
    def _make_model() -> TrainedModel:
        """Create a small trained model for testing."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False
        ) as f:
            f.write(
                "Alice was beginning to get very tired. "
                "The rabbit hole went straight on like a tunnel. "
                "She fell down and down and down. "
                "Q: Who is Alice?\n"
                "A: Alice is a girl who fell down a rabbit hole.\n\n"
                "Q: What happened?\n"
                "A: She fell into Wonderland.\n\n"
            ) * 30
            temp_path = f.name

        try:
            config = TrainingConfig(
                corpus_paths=[temp_path],
                vocab_size=80,
                ctw_depth=3,
                ngrams=[2],
                max_patterns=20,
                tokenizer_sample_chars=2000,
                pattern_sample_tokens=2000,
            )
            pipeline = TrainingPipeline(config)
            return pipeline.train(verbose=0)
        finally:
            os.unlink(temp_path)

    def test_engine_responds(self):
        """Engine should generate a non-empty response."""
        model = self._make_model()
        engine = ConversationEngine(
            model, max_response_tokens=30,
        )
        result = engine.respond("Who is Alice?")
        assert len(result.text) > 0
        assert result.generation_time > 0
        assert result.strategy in ("qa_match", "passage", "fallback")

    def test_conversation_history(self):
        """History should accumulate turns."""
        model = self._make_model()
        engine = ConversationEngine(
            model, max_response_tokens=20,
        )
        engine.respond("Hello")
        engine.respond("How are you?")
        assert len(engine.history) == 4  # 2 user + 2 assistant

    def test_conversation_reset(self):
        """Reset should clear history."""
        model = self._make_model()
        engine = ConversationEngine(
            model, max_response_tokens=20,
        )
        engine.respond("Test")
        assert len(engine.history) > 0
        engine.reset()
        assert len(engine.history) == 0

    def test_context_assembly(self):
        """Context should include passages and Q: A: format."""
        model = self._make_model()
        engine = ConversationEngine(
            model, max_response_tokens=20,
        )
        passages = model.knowledge_base.passages[:2]
        context = engine._build_context(passages, "test question")
        assert "Q: test question" in context
        assert "A:" in context

    def test_response_cleaning(self):
        """Response cleaning should handle repetition."""
        model = self._make_model()
        engine = ConversationEngine(model)
        # Test repetition detection
        repeated = "Hello world. " * 20
        cleaned = engine._clean_response(repeated)
        assert len(cleaned) < len(repeated)

    def test_search(self):
        """Search should work without generating."""
        model = self._make_model()
        engine = ConversationEngine(model)
        result = engine.search("Alice rabbit")
        assert isinstance(result, RetrievalResult)

    def test_stats(self):
        """Stats should return session info."""
        model = self._make_model()
        engine = ConversationEngine(model, max_response_tokens=10)
        stats = engine.stats()
        assert "n_turns" in stats
        assert "vocab_size" in stats


# ===================================================================
#  Run all tests
# ===================================================================

if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
