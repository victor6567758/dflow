from dflow.config import Config
from dflow.tools import MAX_FILE_CHARS, Toolbox, truncate


def test_truncate_cuts_and_says_so():
    assert truncate("abcdef", 3, "[cut]") == "abc\n[cut]"
    assert truncate("abc", 3, "[cut]") == "abc"


def test_read_marks_a_file_that_was_cut(tmp_path):
    (tmp_path / "big.txt").write_text("x" * (MAX_FILE_CHARS + 1))
    assert Toolbox(tmp_path, tmp_path / "out").read("big.txt").endswith("[file truncated]")


def test_ollama_settings_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", "http://example:1")
    monkeypatch.setenv("DFLOW_NUM_CTX", "4096")
    cfg = Config.from_env()
    assert (cfg.ollama_url, cfg.num_ctx) == ("http://example:1", 4096)
