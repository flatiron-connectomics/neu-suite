"""The command line: the parser the docs render, and the `library` subcommand."""

from __future__ import annotations

import subprocess
import sys

import pytest

from neu_recipe import library as lib
from neu_recipe.cli import build_parser, main


def test_the_parser_has_its_subcommands():
    sub = next(a for a in build_parser()._actions if a.dest == "command")
    assert list(sub.choices) == ["run", "status", "library", "help"]


def test_help_is_a_subcommand_as_well_as_a_flag(capsys):
    assert main(["help"]) == 0
    assert "usage: neu-recipe" in capsys.readouterr().out

    assert main(["help", "run"]) == 0
    printed = capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["run", "--help"])
    assert capsys.readouterr().out == printed

    assert main(["help", "nosuch"]) == 2
    assert "invalid choice: 'nosuch'" in capsys.readouterr().err


def test_help_runs_without_importing_the_runner():
    out = subprocess.run([sys.executable, "-c",
                          "import sys; from neu_recipe.cli import build_parser; "
                          "build_parser(); print('neu_recipe.runner' in sys.modules)"],
                         capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"


@pytest.fixture
def library_dir(tmp_path):
    (tmp_path / "fly.toml").write_text(
        '[volume."fly/seg"]\nkind = "segmentation"\nlocation = "s3://my-bucket/seg"\n')
    (tmp_path / "worm.toml").write_text(
        '[volume."worm/img"]\nkind = "image"\nlocation = "s3://my-bucket/img"\n')
    return tmp_path


def test_library_lists_volumes_and_filters_by_specimen(library_dir, capsys):
    assert main(["library", "--library", str(library_dir)]) == 0
    out = capsys.readouterr().out
    assert "fly/seg" in out and "worm/img" in out
    assert main(["library", "worm", "--library", str(library_dir)]) == 0
    out = capsys.readouterr().out
    assert "worm/img" in out and "fly/seg" not in out


def test_library_check_exits_non_zero_on_a_miss(library_dir, monkeypatch, capsys):
    monkeypatch.setattr(lib, "probe", lambda loc: "info" if loc.endswith("seg") else None)
    with pytest.raises(SystemExit, match="1 location"):
        main(["library", "--check", "--library", str(library_dir)])
    out = capsys.readouterr().out
    assert "ok   fly/seg" in out and "MISS worm/img" in out


def test_an_unknown_specimen_is_an_error(library_dir):
    with pytest.raises(SystemExit, match="no volumes for specimen"):
        main(["library", "fish", "--library", str(library_dir)])


def test_steps_and_only_are_one_option_taking_lists():
    parse = build_parser().parse_args
    assert parse(["run", "r.toml", "--steps", "mesh,skel"]).only == ["mesh,skel"]
    assert parse(["run", "r.toml", "--only", "mesh", "--steps", "skel"]).only == ["mesh", "skel"]
    with pytest.raises(SystemExit):
        parse(["run", "r.toml", "--steps", "mesh", "--from", "skel"])


def test_a_dry_run_from_one_step_to_another_prints_that_range(tmp_path, capsys):
    recipe = tmp_path / "r.toml"
    recipe.write_text("".join(f'[[step]]\nname = "{n}"\nrun = "echo {n}"\n' for n in "abcd"))
    assert main(["run", str(recipe), "--dry-run", "--from", "b", "--to", "c"]) == 0
    out = capsys.readouterr().out
    assert "] b\n" in out and "] c\n" in out and "] a\n" not in out and "] d\n" not in out
    with pytest.raises(SystemExit, match="cannot be combined"):
        main(["run", str(recipe), "--dry-run", "--steps", "a", "--to", "c"])


def test_a_dry_run_with_steps_prints_only_those(tmp_path, capsys):
    recipe = tmp_path / "r.toml"
    recipe.write_text("".join(f'[[step]]\nname = "{n}"\nrun = "echo {n}"\n' for n in "abc"))
    assert main(["run", str(recipe), "--dry-run", "--steps", "c,a"]) == 0
    out = capsys.readouterr().out
    assert "] a\n" in out and "] c\n" in out and "] b\n" not in out
    assert "dry run: 2 step(s)" in out
