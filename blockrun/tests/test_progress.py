"""Text progress rows."""

from blockrun import progress_bar, progress_line


def test_only_a_finished_count_reads_100_percent():
    assert "100.0%" in progress_bar(936, 936) and "." not in progress_bar(936, 936).split("]")[0]
    nearly = progress_bar(99_999, 100_000)
    assert "99.9%" in nearly and "." in nearly.split("]")[0]
    assert progress_bar(5, 4) == progress_bar(4, 4)


def test_an_unknown_total_has_no_bar():
    assert progress_bar(3, None) == ""
    assert progress_line("write", "block", 3, None).split() == ["write", "block", "3/", "?"]
