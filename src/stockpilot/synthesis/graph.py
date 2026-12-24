"""Compile a tool graph, then sample the dependency closure against live state."""

import json
import random
from collections import Counter
from dataclasses import asdict
from itertools import pairwise

import networkx as nx

from ..rl.credit import seed_for
from ..rl.environment import Environment, Task, Trace, encode, parse
from ..rl.rewards import allocation, verify
from .world import Controls, intent_for, public_tools, schemas


def dependency_graph(rows):
    """Accept OpenAI functions or MCP inputSchema/outputSchema plus state annotations."""
    graph = nx.DiGraph()
    for row in rows:
        fn = row.get("function", row)
        params = fn.get("parameters", fn.get("inputSchema", {}))
        output = fn.get("outputSchema", row.get("outputSchema", {}))
        effects = row.get("effects", fn.get("x-effects", {}))
        if fn["name"] in graph:
            raise ValueError("Duplicate tool")
        graph.add_node(
            fn["name"],
            inputs=set(params.get("properties", {})),
            outputs=set(output.get("properties", {})) | set(effects.get("outputs", ())),
            reads=set(effects.get("reads", ())),
            writes=set(effects.get("writes", ())),
            requires=set(effects.get("requires", ())),
        )
    for a, src in graph.nodes(data=True):
        for b, dst in graph.nodes(data=True):
            bindings = src["outputs"] & dst["inputs"]
            required = src["writes"] & dst["requires"]
            state = src["writes"] & dst["reads"]
            if a != b and (bindings or required or state):
                graph.add_edge(
                    a, b, parameters=sorted(bindings), requires=sorted(required), state=sorted(state)
                )
    return graph


def closure(graph, sink):
    # Ignore optional readers and reset edges when computing the acyclic prerequisite graph.
    dag = nx.DiGraph()
    dag.add_nodes_from(graph)
    dag.add_edges_from(
        (a, b) for a, b, e in graph.edges(data=True) if (e["requires"] or e["parameters"]) and a != "replan"
    )
    return dag.subgraph(nx.ancestors(dag, sink) | {sink}).copy()


def ready_actions(env, graph):
    s, p = env.state, env.world
    if s.stale:
        return [{"tool": "replan"}]
    missing = (
        []
        if not p
        else [
            {"tool": "ask", "field": field} for i, field in enumerate(p.fields) if not s.disclosed & (1 << i)
        ]
    )
    if missing:
        return missing
    ready = []
    for tool in sorted(graph):
        if tool in ("ask", "replan") or any(not getattr(s, req) for req in graph.nodes[tool]["requires"]):
            continue
        if tool == "query" and not s.queried:
            ready.append({"tool": tool, "sku": env.sku})
        elif tool == "policy" and not s.checked:
            ready.append({"tool": tool})
        elif tool == "plan" and s.proposal is None:
            ready.append(
                {
                    "tool": tool,
                    "available": env.destination.available,
                    "shortage": env.destination.shortage,
                    "allocations": allocation(env),
                }
            )
        elif tool in ("quote", "transfer"):
            for source, qty in (s.proposal["allocations"] if s.proposal else allocation(env)).items():
                if source in s.plan:
                    continue
                if tool == "quote" and source not in s.quotes:
                    ready.append({"tool": tool, "source": source})
                if tool == "transfer" and (not p or not p.controls.checks or source in s.quotes):
                    ready.append({"tool": tool, "source": source, "qty": qty})
        elif tool == "audit" and env.feasible() and not s.audited:
            ready.append({"tool": tool})
        elif tool == "finish" and env.feasible() and s.queried:
            ready.append(
                {"tool": tool, "available": env.destination.available, "shortage": env.destination.shortage}
            )
    # For the native planner, diversity comes from the world and the plan.
    # Keep the same observation order and transfer order as the deployed teacher.
    if not p:
        if not s.queried:
            return [a for a in ready if a["tool"] == "query"]
        if s.proposal and not env.feasible():
            source = next(w for w in s.proposal["allocations"] if w not in s.plan)
            return [a for a in ready if a.get("source") == source]
    return ready


def walk(task, coverage, guided=True):
    env = Environment(task)
    graph = dependency_graph(schemas(env.contract))
    sub = closure(graph, "finish")
    rng = random.Random(seed_for(task.key, "walk"))
    trace, chain = Trace(task, [], []), []
    while not env.done:
        if guided:
            choices = ready_actions(env, graph.subgraph(set(sub) | {"replan"}))
            if not choices:
                raise ValueError("Unsatisfied dependencies")
            weights = []
            for choice in choices:
                tool = choice["tool"]
                tail = chain[-1:] + [tool]
                adjacency = 2 if chain and graph.has_edge(chain[-1], tool) else 1
                weights.append(adjacency / (1 + coverage[">".join(tail)]))
            action = rng.choices(choices, weights)[0]
        else:
            action = canonical_action(env)
        raw = encode(action) if task.spec else json.dumps(action, ensure_ascii=False, separators=(",", ":"))
        trace.actions.append(raw)
        chain.append(action["tool"])
        trace.observations.append(env.step(raw))
    if not verify(env).success or env.state.errors:
        raise ValueError("Unreachable goal or insufficient turn budget")
    return trace, nx.dag_longest_path_length(sub)


def canonical_action(env):
    """Fixed-order solver for the unguided baseline and independent regeneration."""
    if not env.world:
        from ..rl.rewards import planner_action

        return planner_action(env)
    s = env.state
    if s.stale:
        return {"tool": "replan"}
    for i, field in enumerate(env.world.fields):
        if not s.disclosed & (1 << i):
            return {"tool": "ask", "field": field}
    if not s.queried:
        return {"tool": "query", "sku": env.sku}
    if env.task.version > 1 and not s.checked:
        return {"tool": "policy"}
    for w, qty in allocation(env).items():
        if w not in s.plan:
            if env.world.controls.checks and w not in s.quotes:
                return {"tool": "quote", "source": w}
            return {"tool": "transfer", "source": w, "qty": qty}
    if env.world.controls.checks == 2 and not s.audited:
        return {"tool": "audit"}
    return {"tool": "finish", "available": env.destination.available, "shortage": env.destination.shortage}


def family(task):
    if not task.spec:
        return task.key
    v = Controls.model_validate_json(task.spec).inventory_version or task.version
    return Task(task.split, v, task.seed, task.index).key


def signature(trace):
    return [parse(raw).get("tool", "?") for raw in trace.actions]


def combinations(chain):
    elements = [*chain, *(f"{a}>{b}" for a, b in pairwise(chain))]
    if len(chain) > 2:
        elements.append(">".join(chain))
    return elements


def goal(env):
    s = env.state
    # The target records aggregate effects, not an allocation. Equally good sources are interchangeable.
    return {
        "answer": s.answer,
        "units": sum(s.plan.values()),
        "revision": s.revision,
        "sources": "multiple" if len(s.plan) >= 2 else "single" if s.plan else "none",
        "constraints": env.contract.constraints,
        "checks": env.world.controls.checks if env.world else 0,
    }


def synthesize(task, coverage=None, guided=True):
    trace, depth = walk(task, Counter() if coverage is None else coverage, guided)
    end = trace.replay()
    target = goal(end)
    v = {"none": 1, "single": 2, "multiple": 4 if target["revision"] else 3}[target["sources"]]
    env = Environment(task)
    # Generate utterance from observed changes. Reject mismatches with the public contract.
    request = env.world.request(env, intent_for(v)) if env.world else env.messages()[1]["content"]
    if v != task.version or request != env.messages()[1]["content"]:
        raise ValueError("Intent drift")
    chain = signature(trace)
    features = {
        "length": len(chain),
        "depth": depth,
        "tools": len(set(chain)),
        "branches": len(end.state.plan),
        "events": len(env.events),
        "constraints": target["checks"],
        "missing": len(env.world.fields) if env.world else 0,
        "distractions": env.world.controls.distractions if env.world else 0,
    }
    row = {
        "id": task.key,
        "family": family(task),
        "task": asdict(task),
        "sku": env.sku,
        "prompt": env.messages(),
        "tools": public_tools(env),
        "initial": asdict(env.state),
        "events": [asdict(e) for e in env.events],
        "goal": target,
        "features": features,
        "verifier": "stockpilot.synthesis.quality.check",
        "reference": asdict(trace),
    }
    from .quality import check

    if not check(row, trace)["hard_pass"]:
        raise ValueError("Reference failed audit")
    return row


def variant(base, **updates):
    controls = Controls.model_validate({**Controls.model_validate_json(base.spec).model_dump(), **updates})
    return Task(base.split, base.version, base.seed, base.index, encode(controls.model_dump()))
