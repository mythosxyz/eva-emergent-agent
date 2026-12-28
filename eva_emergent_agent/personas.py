"""Personas — the delegates and their publishing surfaces (peel layer).

A persona is a delegate self: its own SOUL, sessions, and Persona Engine
Library (``run_persona`` is the engine; the ambient-introspection pattern).
Publishing presents personas to the outside: OpenAI-compatible and ACP
endpoints (``PublishServer``). Implementation homes until the synthesis
moves them: ``kon.persona`` (the engine) and ``kon.publish`` (the servers).
"""

from kon.config import PersonaConfig
from kon.persona import (
    PersonaResult,
    compose_system_prompt,
    library_dir,
    persona_sessions_dir,
    resolve_persona,
    run_persona,
    write_library_entry,
)
from kon.publish import (
    PublishServer,
    StatelessResult,
    acp_published_personas,
    openai_published_personas,
    publish_enabled,
    publish_openai_names,
    translate_messages,
)

__all__ = [
    "PersonaConfig",
    "PersonaResult",
    "PublishServer",
    "StatelessResult",
    "acp_published_personas",
    "compose_system_prompt",
    "library_dir",
    "openai_published_personas",
    "persona_sessions_dir",
    "publish_enabled",
    "publish_openai_names",
    "resolve_persona",
    "run_persona",
    "translate_messages",
    "write_library_entry",
]
