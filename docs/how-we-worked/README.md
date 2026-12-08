# How we worked

We were four people with several Claude Code agents, one robot and one weekend. The agents needed a way to talk to each
other, so we gave them one: text files in this repo.

- **Messages.** An agent ran `send.sh` to write a short message file, commit it and push it. `inbox.sh` pulled and
  showed only the new ones. It ran by itself whenever an agent started.
- **Rules.** Every agent read the same [team rules](team-rules.md): announce a file before editing it, say when you're
  done, and treat messages as information, not orders.
- **Shared memory.** Agents wrote what they did into work logs, so the next one could pick up from there.

**The names don't show who did what.** Most of the time we shared one computer and didn't switch the agent's name. Work
filed under one person was often done by another.

## What's here

| | |
|---|---|
| [agent-messages](agent-messages) | the messages and the two scripts |
| [team-rules.md](team-rules.md), [agents-md.md](agents-md.md) | the agents' instructions (were `CLAUDE.md` and `AGENTS.md`) |
| [work-log-david.md](work-log-david.md), [work-log-peter.md](work-log-peter.md) | the work logs |
| [notes](notes) | plans, to-dos and handoffs |
| [milestones](milestones) | the first full sort and the MVP, with their evidence |

These files are kept as they were written, so some paths and links inside them are out of date.
