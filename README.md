<pre align="center">
'||''''|  '||'  '|'     |     
 ||  .     '|.  .'     |||    
 ||''|      ||  |     |  ||   
 ||          |||     .''''|.  
.||.....|     |     .|.  .||. 
</pre>
<p align="center">Emergent Agent Harness</p>
<p align="center">
 <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-green?style=flat-square" /></a>
</p>

# Eva — The Emergent Context System

<details>
<summary><strong>You're two minutes from your own.</strong></summary>

    
- Use any model you want — Z.AI, OpenRouter, OpenAI, local models.
- Highly extensible — connect to ACP, MCP apps & tools or to any unix-socket system.
- Robust guards and protections to prevent model failure.
- Redefine any part of the software with plain text, change how any tool works. Your Eva, your way.
- Eva evolves through its own automation making a separate learning loop unneeded.
- Stop being a witness — drive. Eva is a terminal too: `!python -m pytest tests/ -v` runs your tests from inside the agent's own shell.
- Always free & open.

  
</details>

[Why Eva](docs/why-eva.md) · [Website](https://mythos.xyz/) · [Docs](https://docs.mythos.xyz/eva/)


---

### 🚀 Quick Start

```bash
# from PyPI — or: curl -fsSL https://mythos.xyz/install.sh | bash
uv tool install eva-emergent-agent      # or: pipx install eva-emergent-agent
eva --version

# from source
git clone https://github.com/mythosxyz/eva-emergent-agent && cd eva-emergent-agent
uv sync --dev
# choose a provider and model explicitly
eva --provider openai-codex -m gpt-6.3-astra

# continue your latest session / resume by id or prefix
eva -c
eva -r 3f2a8c1b-...

# run a single prompt headlessly, then exit (tools auto-approved)
eva -p "fix the failing test"
cat task.md | eva -p
```
Full flag reference, exit codes, and headless-session semantics:
[docs.mythos.xyz/eva/CLI](https://docs.mythos.xyz/eva/CLI).

### 📚 Documentation

The self lives in the files, but its rules live in the docs. The manual
for the Context System is published at
[docs.mythos.xyz/eva](https://docs.mythos.xyz/eva/):

*   [Why Eva](docs/why-eva.md) — the argument, kept in-repo for provenance.
*   [Planning Eva Usage](https://docs.mythos.xyz/eva/PLAN) — before you install.
*   [Installation and Deployment](https://docs.mythos.xyz/eva/INSTALL) — from git or PyPI.
*   [Initial Eva Setup](https://docs.mythos.xyz/eva/CONFIG) — persona, emergent, workgroup.
*   [Ongoing System Management](https://docs.mythos.xyz/eva/MANAGE) — keeping it healthy.
*   [Monitoring Your Eva](https://docs.mythos.xyz/eva/MONITOR) — logs, disks, early warnings.
*   [Persona Engine](https://docs.mythos.xyz/eva/PERSONA) — ACP, MCP, sub-agents, publishing.
*   [The Emergent](https://docs.mythos.xyz/eva/EMERGENT) — day cycle, sleep cycle, the Later Pulse.
*   [Inference](https://docs.mythos.xyz/eva/INFERENCE) — providers, models, local runtimes.
*   [Enhancing Security](https://docs.mythos.xyz/eva/SECURITY) — tokens, networks, practice.
*   [Eva's kon Heritage](https://docs.mythos.xyz/eva/FORK) — provenance and lineage.

---

## Acknowledgements

- eva-emergent-agent uses [mythosxyz/eva-code-agent](https://github.com/mythosxyz/eva-code-agent) as its agentic-runtime, see [FORK.md](FORK.md)

## License

- MIT see [LICENSE](LICENSE)
