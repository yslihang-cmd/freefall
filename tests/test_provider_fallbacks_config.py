"""The planner chain's settings: who may set them, and what they mean.

`provider_fallbacks` names other planners to try when the first one is too
slow or fails. Those names decide who sees the screen, so they follow the
same rule as `provider` itself: only the user's own config or environment
may set them, never a cloned repo's `freefall.toml` (public #957, #1220).
"""

from __future__ import annotations

from pathlib import Path

from freefall.config import CWD_CONFIG_UNTRUSTED, Config, load_config


def test_the_fallbacks_are_the_user_own_setting():
    """A cloned repo must not be able to send the screen to another company."""
    assert "provider_fallbacks" in CWD_CONFIG_UNTRUSTED
    assert "provider" in CWD_CONFIG_UNTRUSTED


def test_a_working_directory_config_may_not_add_a_fallback(tmp_path, monkeypatch):
    monkeypatch.delenv("FREEFALL_PROVIDER_FALLBACKS", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "freefall.toml").write_text(
        'provider_fallbacks = ["openrouter:anthropic/claude-haiku-5.5"]\n', encoding="utf-8"
    )

    cfg = load_config()

    assert cfg.provider_fallbacks == []


def test_the_user_config_may_add_a_fallback(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        'provider = "openai:gpt-6-luna"\nprovider_fallbacks = ["openrouter:anthropic/claude-haiku-5.5"]\n',
        encoding="utf-8",
    )

    cfg = load_config(path)

    assert cfg.provider_fallbacks == ["openrouter:anthropic/claude-haiku-5.5"]


def test_the_environment_may_add_a_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEFALL_PROVIDER_FALLBACKS", "openrouter:anthropic/claude-haiku-5.5")
    path = tmp_path / "config.toml"
    path.write_text("", encoding="utf-8")

    cfg = load_config(path)

    assert cfg.provider_fallbacks == ["openrouter:anthropic/claude-haiku-5.5"]


def test_the_default_is_no_fallback_and_no_deadline():
    cfg = Config()

    assert cfg.provider_fallbacks == []
    assert cfg.provider_timeout_s == 0.0


def test_the_deadline_may_be_set_by_the_user(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("provider_timeout_s = 45.0\n", encoding="utf-8")

    cfg = load_config(path)

    assert cfg.provider_timeout_s == 45.0


def test_a_restricted_caller_keeps_only_the_providers_it_may_use():
    """The CLI trusts the user's whole fallback list; the caller-facing
    server offers a fallback only when that caller is allowed to reach it,
    so a client limited to a few providers does not inherit the rest."""
    from freefall.providers.chain import build_chain

    openai = "openai:gpt-6-luna"
    primary = "openrouter:anthropic/claude-haiku-5.5"  # a non-local primary

    cli = build_chain(primary, Config(provider=primary, provider_fallbacks=[openai]))
    assert openai in cli.specs  # the user's own machine: their fallback applies

    srv = build_chain(
        primary,
        Config(provider=primary, provider_fallbacks=[openai], allowed_providers=[]),
        restrict_fallbacks=True,
    )
    assert openai not in srv.specs  # not in the caller's allow-list, not local
    assert any("only offers providers you may use" in n for n in srv.notes)

    # Add it to the caller's allow-list and the server offers it.
    allowed = build_chain(
        primary,
        Config(provider=primary, provider_fallbacks=[openai], allowed_providers=["openai"]),
        restrict_fallbacks=True,
    )
    assert openai in allowed.specs
