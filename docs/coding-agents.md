# Coding agents

In your project's folder:

```
uv tool install openpersist
openpersist skill
```

Then ask your agent for what you want, such as "Use openpersist to build an agent that watches my screen and takes notes."

It works with Claude Code, Codex, ChatGPT's desktop app, Antigravity, Gemini CLI and Grok Build. For Hermes, use `openpersist skill --user`, which adds the skill for all your projects and every agent.

Commit the two files that it writes, and your team's agents have them too. After an update of openpersist, run it again.

## ChatGPT on the web, and others

An agent without your files takes this:

```prompt
Read https://raw.githubusercontent.com/Kickass-Labs/openpersist/main/skills/openpersist/SKILL.md and help me build with openpersist.
```
