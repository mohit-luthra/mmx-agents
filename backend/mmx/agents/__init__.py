"""Agents: bounded loops (observe -> plan -> act -> verify -> stop/escalate).

One file per agent. Agents only call tools from mmx.tools for their stage.
"""

from mmx.core.registry import Registry

AGENTS: Registry = Registry("agent")
