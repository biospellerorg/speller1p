"""Local Qwen inference with the CPU executable shipped in the Windows bundle."""
import hashlib
from pathlib import Path
import subprocess
import tempfile

from eeg_speller.llm.backends import chat_api
from eeg_speller.llm.word_candidates import candidates

FOLDER = Path(__file__).resolve().parents[3] / "models" / "qwen"
ENGINE = FOLDER / "llama-completion.exe"
WEIGHTS = FOLDER / "qwen.gguf"
MODEL_ID = "Qwen2.5-1.5B-Instruct-Q4_K_M"


def available():
    return ENGINE.is_file() and WEIGHTS.is_file()


def correction_options(window, letters):
    """Keep the original and allow dictionary alternatives backed by the signal."""
    choices = []
    for i, word in enumerate(window):
        options = [word]
        if letters:
            for variant, share in candidates(word, letters[i]):
                changes = [j for j, pair in enumerate(zip(word, variant)) if pair[0] != pair[1]]
                if share < .05 or len(variant) != len(word) or not 0 < len(changes) <= min(2, len(word)//2):
                    continue
                if all(dict(letters[i][j]).get(variant[j], 0) > 0 for j in changes):
                    options.append(variant)
        choices.append(options)
    return choices


def correction_grammar(choices):
    patterns = ['(' + ' | '.join(f'"{word}"' for word in options) + ')' for options in choices]
    return 'root ::= ' + ' " " '.join(patterns) + '\n'


class BundledQwen:
    uses_letters = True
    version = "bundled-qwen@1"
    model_id = MODEL_ID

    def __init__(self, cfg):
        if not available():
            raise ValueError("Для Qwen нужна автономная сборка с папкой models/qwen")
        self.template = cfg.get("prompt_text") or chat_api.read_prompt()
        chat_api.check_template(self.template)
        self.prompt_hash = hashlib.sha256(self.template.encode()).hexdigest()
        self.timeout = cfg.get("timeout_s", 35)
        self.last_reply = None
        self.last_messages = None

    def correct(self, left_context, window, letters=None):
        self.last_reply = None
        self.last_messages = chat_api.build_messages(self.template, left_context[-200:], window, letters)
        choices = correction_options(window, letters)
        prompt = "".join(
            f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
            for message in self.last_messages
        ) + "<|im_start|>assistant\n"
        with tempfile.TemporaryDirectory(prefix="speller-qwen-") as directory:
            source = Path(directory) / "input.txt"
            source.write_text(prompt, encoding="utf-8", newline="\n")
            grammar = Path(directory) / "output.gbnf"
            grammar.write_text(correction_grammar(choices), encoding="utf-8")
            process = subprocess.run(
                [str(ENGINE), "-m", str(WEIGHTS), "-f", str(source), "--offline",
                 "--grammar-file", str(grammar),
                 "--no-conversation", "--no-display-prompt", "--no-warmup", "--no-escape",
                 "--temp", "0", "-n", "128", "-t", "3", "-c", "4096", "--simple-io"],
                cwd=FOLDER, stdin=subprocess.DEVNULL, capture_output=True, timeout=self.timeout,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        if process.returncode:
            raise RuntimeError(f"llama.cpp ({process.returncode}) {process.stderr.decode('utf8', 'replace')[-160:]}")
        self.last_reply = process.stdout.decode("utf-8").split("<|im_end|>")[0].strip().removesuffix("[end of text]").strip()
        words = chat_api.parse_words(self.last_reply)
        if len(words) != len(window):
            raise ValueError("Qwen изменила число слов")
        return [word if word in options else options[0] for word, options in zip(words, choices)]
