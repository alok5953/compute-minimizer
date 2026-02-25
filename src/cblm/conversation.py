"""
Conversation Engine for CBLM — Hybrid Retrieval-First Intelligence.

Strategy (retrieval-first, not generation-first):
    1. User asks a question
    2. Retrieve top-k relevant passages from the knowledge base
    3. Try to extract a direct answer from Q&A pairs in the corpus
    4. If no Q&A match, compose a response from the most relevant passages
    5. Optionally verify consistency via sheaf cohomology
    6. Update conversation history

The key insight: CBLM's CTW has an 8-token context window, too short for
coherent generation.  But TF-IDF retrieval over 15K+ passages is excellent.
So we use retrieval as the primary intelligence and passage extraction as
the response strategy, rather than trying to generate novel text.

Usage
-----
    model = TrainingPipeline.load_checkpoint("checkpoints/cblm_model.pkl")
    engine = ConversationEngine(model)
    response = engine.respond("Who is Alice?")
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Optional

from src.cblm.knowledge import KnowledgeBase, Passage, RetrievalResult
from src.cblm.train_pipeline import TrainedModel


# ===================================================================
#  Data Classes
# ===================================================================

@dataclass
class Turn:
    """A single conversation turn."""
    role: str               # "user" or "assistant"
    content: str
    timestamp: float = 0.0
    retrieval: RetrievalResult | None = None


@dataclass
class ResponseInfo:
    """Metadata about a generated response."""
    text: str
    retrieval: RetrievalResult | None
    generation_time: float
    n_tokens_generated: int
    strategy: str = "unknown"          # "qa_match", "passage", "fallback"
    consistency_score: float | None = None


# ===================================================================
#  Conversation Engine
# ===================================================================

class ConversationEngine:
    """
    Hybrid retrieval-first conversation engine for CBLM.

    Uses TF-IDF retrieval as the primary intelligence.  For each query:
      1. Retrieve relevant passages
      2. If a Q&A pair matches, extract the answer directly
      3. Otherwise, compose a response from passage sentences
      4. Track conversation history for context

    Parameters
    ----------
    model : TrainedModel
        A trained CBLM model (from TrainingPipeline).
    max_history_turns : int
        Maximum number of conversation turns to keep.
    max_response_tokens : int
        Kept for API compatibility (not used in retrieval mode).
    temperature : float
        Kept for API compatibility.
    top_k : int
        Kept for API compatibility.
    retrieval_top_k : int
        Number of passages to retrieve per query.
    use_consistency : bool
        Whether to run sheaf consistency checking on responses.
    qa_score_threshold : float
        Minimum retrieval score to consider a Q&A match.
    passage_score_threshold : float
        Minimum score to include a passage in response composition.
    """

    def __init__(
        self,
        model: TrainedModel,
        max_history_turns: int = 6,
        max_response_tokens: int = 150,
        temperature: float = 0.7,
        top_k: int = 50,
        retrieval_top_k: int = 8,
        use_consistency: bool = False,
        qa_score_threshold: float = 0.15,
        passage_score_threshold: float = 0.08,
    ):
        self.model = model
        self.tokenizer = model.tokenizer
        self.kb = model.knowledge_base
        self.predictor = model.ensure_predictor()
        self.max_history_turns = max_history_turns
        self.max_response_tokens = max_response_tokens
        self.temperature = temperature
        self.top_k = top_k
        self.retrieval_top_k = retrieval_top_k
        self.use_consistency = use_consistency
        self.qa_score_threshold = qa_score_threshold
        self.passage_score_threshold = passage_score_threshold
        self.history: list[Turn] = []

    # ───────────────────────────────────────────────────────────
    #  Main API
    # ───────────────────────────────────────────────────────────

    def respond(self, user_input: str, verbose: int = 0) -> ResponseInfo:
        """
        Generate a response to user input.

        Strategy:
          1. Retrieve top passages
          2. Try Q&A extraction (highest quality)
          3. Fall back to passage composition
          4. Last resort: generic fallback
        """
        t0 = time.time()

        # 0. Check for meta-questions (about the system itself)
        meta_response = self._check_meta_question(user_input)
        if meta_response:
            gen_time = time.time() - t0
            self.history.append(Turn(
                role="user", content=user_input,
                timestamp=time.time(),
            ))
            self.history.append(Turn(
                role="assistant", content=meta_response,
                timestamp=time.time(),
            ))
            return ResponseInfo(
                text=meta_response,
                retrieval=RetrievalResult(
                    passages=[], scores=[], query_terms=[],
                    retrieval_time=0,
                ),
                generation_time=gen_time,
                n_tokens_generated=0,
                strategy="meta",
            )

        # 1. Retrieve relevant passages
        retrieval = self.kb.retrieve(user_input, top_k=self.retrieval_top_k)

        if verbose >= 1:
            print(f"  Retrieved {len(retrieval.passages)} passages "
                  f"in {retrieval.retrieval_time:.3f}s")
            for i, (p, s) in enumerate(zip(retrieval.passages, retrieval.scores)):
                print(f"    [{s:.3f}] {p.source}: {p.text[:60]}...")

        # 2. Try Q&A extraction — first from dedicated Q&A passages,
        #    then from all retrieved passages
        response_text, strategy = self._try_qa_extraction(
            user_input, retrieval.passages, retrieval.scores
        )

        # 2b. If no match in retrieved passages, search Q&A source directly
        if response_text is None:
            qa_passages = [p for p in self.kb.passages if p.source == "qa_pairs"]
            if qa_passages:
                # Score Q&A passages against query
                query_terms = self.kb._tokenize(user_input)
                query_vec = self.kb._compute_tfidf(query_terms)
                if query_vec:
                    import math
                    qnorm = math.sqrt(sum(v*v for v in query_vec.values()))
                    scored_qa = []
                    for p in qa_passages:
                        s = self.kb._cosine_similarity(query_vec, qnorm, p.tfidf)
                        if s > 0:
                            scored_qa.append((p, s))
                    scored_qa.sort(key=lambda x: x[1], reverse=True)
                    if scored_qa:
                        qa_p = [x[0] for x in scored_qa[:5]]
                        qa_s = [x[1] for x in scored_qa[:5]]
                        response_text, strategy = self._try_qa_extraction(
                            user_input, qa_p, qa_s
                        )

        # 3. If no Q&A match, compose from passages
        if response_text is None:
            response_text, strategy = self._compose_from_passages(
                user_input, retrieval.passages, retrieval.scores
            )

        # 4. If still nothing, fallback
        if response_text is None:
            response_text = self._generate_fallback(user_input)
            strategy = "fallback"

        if verbose >= 2:
            print(f"  Strategy: {strategy}")
            print(f"  Response: {response_text[:100]}...")

        # 5. Optional consistency check
        consistency_score = None
        if self.use_consistency:
            try:
                from src.cblm.consistency import ConsistencyChecker
                checker = ConsistencyChecker(min_overlap=1)
                result = checker.check(response_text)
                consistency_score = result.score
            except Exception:
                pass

        gen_time = time.time() - t0

        # 6. Update history
        self.history.append(Turn(
            role="user", content=user_input,
            timestamp=time.time(), retrieval=retrieval,
        ))
        self.history.append(Turn(
            role="assistant", content=response_text,
            timestamp=time.time(),
        ))

        return ResponseInfo(
            text=response_text,
            retrieval=retrieval,
            generation_time=gen_time,
            n_tokens_generated=0,
            strategy=strategy,
            consistency_score=consistency_score,
        )

    def respond_streaming(self, user_input: str, callback=None) -> ResponseInfo:
        """
        Generate a response, calling callback(char) for each character.

        Since we use retrieval-first (not token generation), we simulate
        streaming by yielding characters from the composed response.
        """
        result = self.respond(user_input)

        # Stream the response character by character
        if callback:
            for char in result.text:
                callback(char)

        return result

    # ───────────────────────────────────────────────────────────
    #  Strategy 1: Q&A Extraction
    # ───────────────────────────────────────────────────────────

    def _try_qa_extraction(
        self,
        query: str,
        passages: list[Passage],
        scores: list[float],
    ) -> tuple[str | None, str]:
        """
        Try to find a Q&A pair in retrieved passages that matches the query.

        Looks for passages containing "Q: ... A: ..." patterns and checks
        if the question is similar to the user's query.

        Returns (answer_text, strategy) or (None, "") if no match.
        """
        if not passages:
            return None, ""

        query_lower = query.lower().strip().rstrip("?").strip()

        best_answer = None
        best_similarity = 0.0

        for passage, score in zip(passages, scores):
            if score < self.qa_score_threshold:
                continue

            # Extract all Q&A pairs from this passage
            qa_pairs = self._extract_qa_pairs(passage.text)

            for q, a in qa_pairs:
                # Compare query to the Q in this pair
                q_lower = q.lower().strip().rstrip("?").strip()
                similarity = self._query_similarity(query_lower, q_lower)

                # Boost score if passage source is qa_pairs
                if passage.source == "qa_pairs":
                    similarity *= 1.3

                if similarity > best_similarity and similarity > 0.3:
                    best_similarity = similarity
                    best_answer = a.strip()

        if best_answer:
            return best_answer, "qa_match"

        return None, ""

    @staticmethod
    def _extract_qa_pairs(text: str) -> list[tuple[str, str]]:
        """Extract Q&A pairs from text containing 'Q: ... A: ...' patterns."""
        pairs = []

        # Split on Q: markers
        parts = re.split(r'\nQ:\s*', text)
        for part in parts:
            # Each part should have Q text then A: answer
            match = re.match(r'(.+?)\nA:\s*(.+?)(?:\n\n|\nQ:|\Z)', part, re.DOTALL)
            if match:
                q = match.group(1).strip()
                a = match.group(2).strip()
                if q and a:
                    pairs.append((q, a))

        # Also try if text starts with Q:
        if text.lstrip().startswith("Q:"):
            first = text.lstrip()[2:].strip()
            match = re.match(r'(.+?)\nA:\s*(.+?)(?:\n\n|\nQ:|\Z)', first, re.DOTALL)
            if match:
                q = match.group(1).strip()
                a = match.group(2).strip()
                if q and a and (q, a) not in pairs:
                    pairs.append((q, a))

        return pairs

    @staticmethod
    def _query_similarity(query: str, candidate: str) -> float:
        """
        Compute similarity between user query and a candidate question.

        Uses a combination of:
          - Word overlap (Jaccard)
          - Sequence matching (edit distance proxy)
        """
        # Word overlap
        q_words = set(query.lower().split())
        c_words = set(candidate.lower().split())

        # Remove very common words for better matching
        stop = {"who", "what", "where", "when", "why", "how", "is", "the",
                "a", "an", "in", "of", "and", "to", "was", "are", "do",
                "does", "did", "tell", "me", "about", "can", "you"}
        q_content = q_words - stop
        c_content = c_words - stop

        if not q_content or not c_content:
            # Fall back to full word sets if removing stop words leaves nothing
            q_content = q_words
            c_content = c_words

        if not q_content or not c_content:
            return 0.0

        # Jaccard similarity on content words
        intersection = q_content & c_content
        union = q_content | c_content
        jaccard = len(intersection) / len(union) if union else 0.0

        # Sequence matching for phrase-level similarity
        seq = SequenceMatcher(None, query.lower(), candidate.lower())
        seq_ratio = seq.ratio()

        # Weighted combination
        return 0.6 * jaccard + 0.4 * seq_ratio

    # ───────────────────────────────────────────────────────────
    #  Strategy 2: Passage Composition
    # ───────────────────────────────────────────────────────────

    def _compose_from_passages(
        self,
        query: str,
        passages: list[Passage],
        scores: list[float],
    ) -> tuple[str | None, str]:
        """
        Compose a response by extracting relevant sentences from passages.

        Selects the most query-relevant sentences from the top passages
        and assembles them into a coherent response.
        """
        if not passages or not scores:
            return None, ""

        # Only use passages above threshold
        good_passages = [
            (p, s) for p, s in zip(passages, scores)
            if s >= self.passage_score_threshold
        ]

        if not good_passages:
            return None, ""

        # Extract and score individual sentences
        query_words = set(re.findall(r'[a-zA-Z]{3,}', query.lower()))
        scored_sentences: list[tuple[str, float]] = []

        for passage, pscore in good_passages[:5]:  # top 5 passages
            sentences = self._split_sentences(passage.text)
            for sent in sentences:
                sent = sent.strip()
                if len(sent) < 20:
                    continue
                # Score by word overlap with query
                sent_words = set(re.findall(r'[a-zA-Z]{3,}', sent.lower()))
                overlap = len(query_words & sent_words)
                # Combine passage retrieval score with sentence relevance
                sent_score = pscore * (1 + overlap * 0.5)
                scored_sentences.append((sent, sent_score))

        if not scored_sentences:
            return None, ""

        # Sort by score, take top sentences
        scored_sentences.sort(key=lambda x: x[1], reverse=True)

        # Deduplicate similar sentences
        selected = []
        selected_texts: set[str] = set()
        for sent, score in scored_sentences:
            # Skip if too similar to already selected
            sent_lower = sent.lower()
            if any(SequenceMatcher(None, sent_lower, s.lower()).ratio() > 0.7
                   for s in selected):
                continue
            selected.append(sent)
            if len(selected) >= 4:
                break

        if not selected:
            return None, ""

        # Join sentences into response
        response = " ".join(selected)

        # Clean up
        response = re.sub(r'\s+', ' ', response).strip()

        # Trim to last complete sentence if too long
        if len(response) > 600:
            response = self._trim_to_sentence(response[:600])

        if len(response) < 10:
            return None, ""

        return response, "passage"

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Split text into sentences."""
        # Split on sentence-ending punctuation followed by space or end
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    # ───────────────────────────────────────────────────────────
    #  Meta-questions (about the system itself)
    # ───────────────────────────────────────────────────────────

    def _check_meta_question(self, query: str) -> str | None:
        """
        Check if the query is about the system itself (greetings, identity,
        how-it-works).  These are handled before retrieval to avoid matching
        irrelevant book passages.

        Returns response string or None if not a meta-question.
        """
        q_lower = query.lower().strip()
        q_clean = q_lower.rstrip("!?.").strip()

        # Greetings
        greetings = {"hello", "hi", "hey", "greetings", "good morning",
                     "good afternoon", "good evening", "howdy", "sup"}
        if q_clean in greetings:
            return ("Hello! I'm CBLM, a compression-based language model. "
                    "I can answer questions about the books in my knowledge "
                    "base. Try asking about Alice in Wonderland, Sherlock "
                    "Holmes, Pride and Prejudice, or other classics.")

        # Identity questions
        identity_patterns = [
            "who are you", "what are you", "tell me about yourself",
            "introduce yourself", "what is cblm", "what is your name",
        ]
        if any(p in q_lower for p in identity_patterns):
            return ("I am CBLM, a Compression-Based Language Model built "
                    "entirely from mathematical principles — no neural networks, "
                    "no gradient descent. I use compression theory, information "
                    "geometry, and retrieval to answer questions about the books "
                    "in my knowledge base.")

        # How-it-works questions
        how_patterns = [
            "how do you work", "how are you built", "how were you made",
            "how were you trained", "what technology", "how are you different",
        ]
        if any(p in q_lower for p in how_patterns):
            return ("I work by compressing text using mathematical models: "
                    "Context Tree Weighting for local patterns, n-gram models "
                    "for word sequences, and TF-IDF retrieval for finding "
                    "relevant passages. My core principle is that the best "
                    "predictor is the best compressor — this comes from "
                    "Solomonoff induction in algorithmic information theory.")

        # Farewell
        farewells = {"bye", "goodbye", "see you", "farewell", "thanks bye",
                     "thank you bye"}
        if q_clean in farewells:
            return "Goodbye! Feel free to come back anytime with questions."

        # Thanks
        thanks = {"thanks", "thank you", "thx", "ty"}
        if q_clean in thanks:
            return "You're welcome! Let me know if you have more questions."

        return None

    # ───────────────────────────────────────────────────────────
    #  Strategy 3: Fallback
    # ───────────────────────────────────────────────────────────

    def _generate_fallback(self, query: str) -> str:
        """Generate a fallback response when retrieval finds nothing useful."""
        # Generic fallback
        return ("I don't have enough information to answer that question "
                "well. I can best answer questions about the books in my "
                "knowledge base: Alice in Wonderland, Sherlock Holmes, "
                "Pride and Prejudice, Frankenstein, Moby Dick, Dracula, "
                "Great Expectations, The Prince, and Jekyll & Hyde.")

    # ───────────────────────────────────────────────────────────
    #  Response Cleaning (kept for compatibility)
    # ───────────────────────────────────────────────────────────

    def _clean_response(self, text: str) -> str:
        """
        Post-process generated text into a coherent response.
        """
        # Remove control chars (keep newlines and tabs)
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)

        # Normalize whitespace
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = text.strip()

        # Detect repetition: if any 15+ char substring appears 3+ times, truncate
        text = self._truncate_repetition(text, window=15, max_repeats=3)

        # Trim to last complete sentence
        text = self._trim_to_sentence(text)

        # Cap length
        if len(text) > 600:
            text = self._trim_to_sentence(text[:600])

        # If we ended up with nothing, return a fallback
        if len(text.strip()) < 5:
            text = "I'm not sure how to answer that based on what I know."

        return text.strip()

    @staticmethod
    def _truncate_repetition(
        text: str,
        window: int = 15,
        max_repeats: int = 3,
    ) -> str:
        """Find and truncate repetitive text."""
        if len(text) < window * 2:
            return text

        for i in range(window, len(text) - window):
            substr = text[i:i + window]
            count = text.count(substr)
            if count >= max_repeats:
                # Find the second occurrence and truncate there
                first = text.find(substr)
                second = text.find(substr, first + 1)
                if second > first:
                    return text[:second].rstrip()

        return text

    @staticmethod
    def _trim_to_sentence(text: str) -> str:
        """Trim text to the last complete sentence."""
        if not text:
            return text

        # Look for sentence-ending punctuation
        last_end = -1
        for i in range(len(text) - 1, -1, -1):
            if text[i] in ".!?":
                last_end = i + 1
                break

        if last_end > len(text) // 3:
            return text[:last_end].strip()

        return text.strip()

    # ───────────────────────────────────────────────────────────
    #  Context Assembly (kept for compatibility)
    # ───────────────────────────────────────────────────────────

    def _build_context(
        self,
        passages: list[Passage],
        user_input: str,
    ) -> str:
        """
        Assemble the context string (used for verbose display).
        """
        parts = []

        if passages:
            for p in passages:
                text = p.text[:400].strip()
                parts.append(text)
            parts.append("")

        recent = self.history[-(self.max_history_turns * 2):]
        for turn in recent:
            if turn.role == "user":
                parts.append(f"Q: {turn.content}")
            elif turn.role == "assistant":
                parts.append(f"A: {turn.content}")
                parts.append("")

        parts.append(f"Q: {user_input}")
        parts.append("A:")

        return "\n".join(parts)

    # ───────────────────────────────────────────────────────────
    #  Session Management
    # ───────────────────────────────────────────────────────────

    def reset(self) -> None:
        """Clear conversation history."""
        self.history = []

    def search(self, query: str, top_k: int = 5) -> RetrievalResult:
        """Search the knowledge base without generating a response."""
        return self.kb.retrieve(query, top_k=top_k)

    def stats(self) -> dict:
        """Return session statistics."""
        return {
            "n_turns": len(self.history),
            "n_user_turns": sum(1 for t in self.history if t.role == "user"),
            "n_passages": self.kb.n_passages,
            "n_sources": len(self.kb.sources()),
            "vocab_size": self.tokenizer.vocab_size,
            "n_models": len(self.predictor.models),
        }
