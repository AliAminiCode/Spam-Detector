import pytest

from spam_detector import cli, preprocessing

preprocessing.ensure_nltk_data()


def test_cli_flags_obvious_spam(capsys):
    assert cli.main(["WINNER!! You have won a free prize, click here now to claim"]) == 0
    assert capsys.readouterr().out.strip() == "SPAM"


def test_cli_flags_obvious_ham(capsys):
    assert cli.main(["Hey, are we still on for lunch tomorrow?"]) == 0
    assert capsys.readouterr().out.strip() == "HAM"


def test_cli_verbose_shows_processed_text_and_score(capsys):
    assert cli.main(["--verbose", "Hey, are we still on for lunch tomorrow?"]) == 0
    output = capsys.readouterr().out
    assert output.splitlines()[0] == "HAM"
    assert "processed:" in output
    assert "score:" in output


def test_cli_reports_error_when_model_is_missing(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "PROJECT_ROOT", str(tmp_path))
    assert cli.main(["hello"]) == 1
    assert "Error" in capsys.readouterr().err


def test_cli_requires_a_message():
    with pytest.raises(SystemExit):
        cli.main([])