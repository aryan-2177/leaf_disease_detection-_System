from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import networkx as nx


@dataclass(frozen=True)
class FusionGraphConfig:
    max_items_per_section: int = 8
    figsize: Tuple[int, int] = (10, 6)


def _as_list(x: Any) -> List[str]:
    if x is None:
        return []
    if isinstance(x, str):
        s = x.strip()
        return [s] if s else []
    if isinstance(x, list):
        out: List[str] = []
        for i in x:
            if i is None:
                continue
            s = str(i).strip()
            if s:
                out.append(s)
        return out
    return []


def _limit(items: Iterable[str], n: int) -> List[str]:
    out = []
    for s in items:
        if len(out) >= n:
            break
        out.append(s)
    return out


def build_fusion_graph(
    analysis: Dict[str, Any],
    cfg: FusionGraphConfig | None = None,
):
    """
    Build a simple "fusion graph" of the model output:
    Disease -> Symptoms / Causes / Treatment.

    This is presentation-friendly and helps explain the system outputs
    even though the core model is a hosted Transformer (Llama Vision).
    """
    cfg = cfg or FusionGraphConfig()

    disease_name = (analysis.get("disease_name") or "").strip()
    disease_type = (analysis.get("disease_type") or "").strip()
    disease_detected = bool(analysis.get("disease_detected", False))

    if not disease_name:
        if disease_detected and disease_type and disease_type != "healthy":
            disease_name = f"{disease_type.title()} (unspecified)"
        elif disease_type == "healthy" or not disease_detected:
            disease_name = "Healthy"
        else:
            disease_name = "Unknown"

    symptoms = _limit(_as_list(analysis.get("symptoms")), cfg.max_items_per_section)
    causes = _limit(_as_list(analysis.get("possible_causes")), cfg.max_items_per_section)
    treatment = _limit(_as_list(analysis.get("treatment")), cfg.max_items_per_section)

    G = nx.DiGraph()

    root = f"Disease: {disease_name}"
    G.add_node(root, kind="root")

    def add_section(section: str, items: List[str]):
        sec = f"{section}"
        G.add_node(sec, kind="section")
        G.add_edge(root, sec)
        for item in items:
            node = f"{section}: {item}"
            G.add_node(node, kind=section.lower())
            G.add_edge(sec, node)

    add_section("Symptoms", symptoms or ["(none returned)"])
    add_section("Causes", causes or ["(none returned)"])
    add_section("Treatment", treatment or ["(none returned)"])

    # Layout + drawing
    fig = plt.figure(figsize=cfg.figsize)
    ax = fig.add_subplot(1, 1, 1)
    ax.set_axis_off()

    pos = nx.spring_layout(G, seed=7, k=0.9)

    def nodes_of(kind: str) -> List[str]:
        return [n for n, a in G.nodes(data=True) if a.get("kind") == kind]

    nx.draw_networkx_edges(G, pos, ax=ax, arrows=False, alpha=0.35, width=1.2)

    nx.draw_networkx_nodes(G, pos, nodelist=nodes_of("root"), node_color="#1565C0", node_size=1500, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=nodes_of("section"), node_color="#90CAF9", node_size=1200, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=nodes_of("symptoms"), node_color="#C8E6C9", node_size=900, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=nodes_of("causes"), node_color="#FFE0B2", node_size=900, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=nodes_of("treatment"), node_color="#E1BEE7", node_size=900, ax=ax)

    nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)
    fig.tight_layout()
    return fig

