"""
Interactive Chat CLI for CBLM.

Provides a REPL interface for conversing with the compression-based
language model.  Loads a trained model checkpoint and enters a chat
loop where the user can ask questions and receive responses.

Usage
-----
    # Start chat (auto-loads checkpoint)
    python -m src.cblm.chat

    # With specific checkpoint
    python -m src.cblm.chat --checkpoint checkpoints/cblm_model.pkl

    # Quick mode (smaller model for testing)
    python -m src.cblm.chat --quick
"""

from __future__ import annotations

import os
import sys
import time
import argparse

from src.cblm.train_pipeline import TrainingPipeline, TrainingConfig, TrainedModel
from src.cblm.conversation import ConversationEngine


# ===================================================================
#  ANSI Colors
# ===================================================================

class Colors:
    BOLD = "\033[1m"
    DIM = "\033[2m"
    CYAN = "\033[36m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    RESET = "\033[0m"

    @classmethod
    def disable(cls):
        cls.BOLD = cls.DIM = cls.CYAN = cls.GREEN = ""
        cls.YELLOW = cls.BLUE = cls.MAGENTA = cls.RESET = ""


# ===================================================================
#  Chat CLI
# ===================================================================

class ChatCLI:
    """Interactive chat interface for CBLM."""

    def __init__(
        self,
        checkpoint_path: str | None = None,
        verbose: int = 0,
        quick: bool = False,
    ):
        self.checkpoint_path = checkpoint_path
        self.verbose = verbose
        self.quick = quick
        self.engine: ConversationEngine | None = None

    def start(self) -> None:
        """Start the interactive chat session."""
        # Detect terminal color support
        if not sys.stdout.isatty():
            Colors.disable()

        self._print_banner()

        # Load or train model
        model = self._load_model()
        if model is None:
            return

        # Create conversation engine
        self.engine = ConversationEngine(
            model,
            max_history_turns=6,
            max_response_tokens=150 if not self.quick else 80,
            temperature=0.7,
            top_k=50,
            retrieval_top_k=5,
        )

        self._print_ready(model)

        # Enter REPL
        self._repl()

    def _print_banner(self) -> None:
        c = Colors
        print()
        print(f"{c.CYAN}{'=' * 62}{c.RESET}")
        print(f"{c.CYAN}  {c.BOLD}CBLM Assistant{c.RESET}"
              f"{c.CYAN} -- Compression-Based Language Model{c.RESET}")
        print(f"{c.DIM}  No neural networks. No gradient descent. Pure mathematics.{c.RESET}")
        print(f"{c.CYAN}{'=' * 62}{c.RESET}")
        print()

    def _print_ready(self, model: TrainedModel) -> None:
        c = Colors
        kb = model.knowledge_base
        print(f"{c.DIM}  Model:     {model.tokenizer.vocab_size} vocab, "
              f"CTW-{model.config.ctw_depth} + "
              f"{'/'.join(str(n) for n in model.config.ngrams)}-gram{c.RESET}")
        print(f"{c.DIM}  Knowledge: {kb.n_passages} passages from "
              f"{len(kb.sources())} sources "
              f"({kb.total_chars() // 1024} KB){c.RESET}")
        print(f"{c.DIM}  Commands:  /help /reset /stats /search /quit{c.RESET}")
        print(f"{c.CYAN}{'─' * 62}{c.RESET}")
        print()

    def _load_model(self) -> TrainedModel | None:
        """Load model from checkpoint or train if needed."""
        c = Colors

        # Try to load checkpoint
        if self.checkpoint_path and os.path.exists(self.checkpoint_path):
            print(f"{c.DIM}Loading model from {self.checkpoint_path}...{c.RESET}")
            t0 = time.time()
            model = TrainingPipeline.load_checkpoint(self.checkpoint_path)
            print(f"{c.DIM}Loaded in {time.time() - t0:.1f}s{c.RESET}")
            return model

        # Try default checkpoint path
        default_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "checkpoints", "cblm_model.pkl"
        )
        if os.path.exists(default_path):
            print(f"{c.DIM}Loading model from {default_path}...{c.RESET}")
            t0 = time.time()
            model = TrainingPipeline.load_checkpoint(default_path)
            print(f"{c.DIM}Loaded in {time.time() - t0:.1f}s{c.RESET}")
            return model

        # No checkpoint found — offer to train
        print(f"{c.YELLOW}No model checkpoint found.{c.RESET}")

        # Check if corpus exists
        corpus_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "data", "corpus"
        )
        alice_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "data", "alice.txt"
        )

        has_corpus = os.path.isdir(corpus_dir) and any(
            f.endswith(".txt") for f in os.listdir(corpus_dir)
        )
        has_alice = os.path.exists(alice_path)

        if not has_corpus and not has_alice:
            print(f"{c.YELLOW}No training data found.{c.RESET}")
            print(f"  Run: python data/download_corpus.py")
            print(f"  Or place .txt files in data/corpus/")
            return None

        print(f"Training a {'quick' if self.quick else 'full'} model...")
        print()

        config = TrainingConfig(
            corpus_dir=corpus_dir if has_corpus else "",
            corpus_paths=[alice_path] if has_alice and not has_corpus else [],
            vocab_size=400 if self.quick else 1000,
            ctw_depth=6 if self.quick else 8,
            ngrams=[2, 3] if self.quick else [2, 3, 4],
            max_train_chars=50_000 if self.quick else None,
        )

        # Add Q&A pairs if they exist
        qa_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "data", "qa_pairs.txt"
        )
        if os.path.exists(qa_path):
            config.corpus_paths.append(qa_path)

        pipeline = TrainingPipeline(config)
        model = pipeline.train(verbose=1)

        # Save checkpoint
        os.makedirs(os.path.dirname(default_path), exist_ok=True)
        print(f"\n{c.DIM}Saving checkpoint to {default_path}...{c.RESET}")
        pipeline.save_checkpoint(model, default_path)
        print(f"{c.DIM}Saved.{c.RESET}")
        print()

        return model

    # ───────────────────────────────────────────────────────────
    #  REPL
    # ───────────────────────────────────────────────────────────

    def _repl(self) -> None:
        """Main read-eval-print loop."""
        c = Colors

        while True:
            try:
                user_input = input(f"{c.GREEN}{c.BOLD}You:{c.RESET} ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                print(f"\n{c.DIM}Goodbye!{c.RESET}")
                break

            if not user_input:
                continue

            # Handle commands (only recognized ones)
            if user_input.startswith("/"):
                known = {"/quit", "/exit", "/q", "/help", "/reset",
                         "/stats", "/search", "/sources"}
                first_word = user_input.split()[0].lower()
                if first_word in known:
                    should_continue = self._handle_command(user_input)
                    if not should_continue:
                        break
                    continue
                # Not a known command — treat as a regular question
                # (strip the accidental "/" prefix)
                user_input = user_input.lstrip("/")

            # Generate response
            print(f"\n{c.BLUE}{c.BOLD}CBLM:{c.RESET} ", end="", flush=True)

            try:
                # Use streaming for real-time output
                def _stream_char(char):
                    print(char, end="", flush=True)
                    time.sleep(0.008)  # slight delay for visual effect

                result = self.engine.respond_streaming(
                    user_input,
                    callback=_stream_char,
                )
                print()  # newline after streaming

                if self.verbose >= 1:
                    print(f"{c.DIM}  [{result.generation_time:.2f}s, "
                          f"strategy={result.strategy}, "
                          f"{len(result.retrieval.passages)} passages]{c.RESET}")
            except Exception as e:
                print(f"\n{c.YELLOW}Error: {e}{c.RESET}")

            print()

    def _handle_command(self, cmd: str) -> bool:
        """Handle slash commands. Returns False if should quit."""
        c = Colors
        parts = cmd.split(maxsplit=1)
        command = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""

        if command in ("/quit", "/exit", "/q"):
            print(f"\n{c.DIM}Goodbye!{c.RESET}")
            return False

        elif command == "/help":
            print(f"\n{c.CYAN}Commands:{c.RESET}")
            print(f"  {c.BOLD}/help{c.RESET}           Show this help")
            print(f"  {c.BOLD}/reset{c.RESET}          Clear conversation history")
            print(f"  {c.BOLD}/stats{c.RESET}          Show session statistics")
            print(f"  {c.BOLD}/search <query>{c.RESET} Search knowledge base")
            print(f"  {c.BOLD}/sources{c.RESET}        List knowledge base sources")
            print(f"  {c.BOLD}/quit{c.RESET}           Exit chat")
            print()

        elif command == "/reset":
            self.engine.reset()
            print(f"{c.DIM}Conversation history cleared.{c.RESET}\n")

        elif command == "/stats":
            stats = self.engine.stats()
            print(f"\n{c.CYAN}Session Statistics:{c.RESET}")
            print(f"  Turns:     {stats['n_user_turns']} user, "
                  f"{stats['n_turns']} total")
            print(f"  Passages:  {stats['n_passages']}")
            print(f"  Sources:   {stats['n_sources']}")
            print(f"  Vocab:     {stats['vocab_size']} tokens")
            print(f"  Models:    {stats['n_models']}")
            print()

        elif command == "/search":
            if not arg:
                print(f"{c.YELLOW}Usage: /search <query>{c.RESET}\n")
            else:
                results = self.engine.search(arg, top_k=5)
                print(f"\n{c.CYAN}Search results for '{arg}':{c.RESET}")
                if not results.passages:
                    print(f"  {c.DIM}No results found.{c.RESET}")
                else:
                    for i, (p, s) in enumerate(
                        zip(results.passages, results.scores)
                    ):
                        print(f"\n  {c.BOLD}[{i+1}]{c.RESET} "
                              f"{c.DIM}({p.source}, score={s:.3f}){c.RESET}")
                        # Show first 200 chars
                        text = p.text[:200].replace("\n", " ")
                        print(f"  {text}...")
                print()

        elif command == "/sources":
            sources = self.engine.kb.sources()
            print(f"\n{c.CYAN}Knowledge Base Sources:{c.RESET}")
            for s in sources:
                count = sum(1 for p in self.engine.kb.passages if p.source == s)
                print(f"  {s}: {count} passages")
            print()

        else:
            print(f"{c.YELLOW}Unknown command: {command}. "
                  f"Type /help for help.{c.RESET}\n")

        return True


# ===================================================================
#  Entry Point
# ===================================================================

def main():
    parser = argparse.ArgumentParser(
        description="CBLM Interactive Chat"
    )
    parser.add_argument(
        "--checkpoint", "-c",
        default=None,
        help="Path to model checkpoint (.pkl)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use quick/small model for testing",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="count", default=0,
        help="Increase verbosity",
    )
    args = parser.parse_args()

    cli = ChatCLI(
        checkpoint_path=args.checkpoint,
        verbose=args.verbose,
        quick=args.quick,
    )
    cli.start()


if __name__ == "__main__":
    main()
