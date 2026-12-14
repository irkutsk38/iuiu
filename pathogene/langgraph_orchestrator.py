from typing import TypedDict, Annotated, List, Dict, Any
from langgraph.graph import StateGraph, END
import config
from src.rag_module import ACMGRAGRetriever

# --- Состояние графа ---
class AgentState(TypedDict):
    variant: Dict[str, Any]
    clinvar_status: str
    vep_consequence: str
    rag_context: List[Dict]
    acmg_criteria: List[str]
    final_class: str
    reasoning: str
    conflict_flag: bool

# --- Узлы графа (агенты) ---
def agent_vep_clinvar(state: AgentState) -> AgentState:
    """Агент Agent-ClinVar/VEP Annotator: извлечение априорных данных."""
    # (в реальности – вызов api_clients.AnnotatorOrchestrator)
    state["clinvar_status"] = state["variant"].get("clinvar_status", "unknown")
    state["vep_consequence"] = state["variant"].get("vep_consequence", "unknown")
    return state

def agent_rag(state: AgentState) -> AgentState:
    """Агент Agent-RAG Medical Expert: извлечение контекста из ChromaDB."""
    retriever = ACMGRAGRetriever()
    query = (f"Variant in gene {state['variant'].get('GENE')} "
             f"with consequence {state['vep_consequence']}")
    state["rag_context"] = retriever.retrieve(query)
    return state

def agent_acmg_reasoning(state: AgentState) -> AgentState:
    """Агент сопоставления фактов с критериями ACMG/AMP."""
    criteria = []
    conflict = False

    # PVS1: null variant (frameshift, stop_gained)
    if state["vep_consequence"] in ("frameshift_variant", "stop_gained",
                                     "splice_acceptor_variant"):
        criteria.append("PVS1")

    # PM2: absent in gnomAD
    if state["clinvar_status"] == "absent_in_gnomad":
        criteria.append("PM2")

    # BA1: частота > 5% → доброкачественный
    if state["clinvar_status"] == "common_in_gnomad":
        criteria.append("BA1")
        if "PVS1" in criteria:
            conflict = True  # противоречие критериев

    # PP3: in-silico предикторы подтверждают
    if state["variant"].get("pathogenic_prob", 0) > 0.7:
        criteria.append("PP3")

    state["acmg_criteria"] = criteria
    state["conflict_flag"] = conflict

    # Итоговая классификация
    if conflict:
        state["final_class"] = "VUS"
        state["reasoning"] = "Conflict Rules: одновременно PVS1 и BA1"
    elif "PVS1" in criteria and len(criteria) >= 2:
        state["final_class"] = "Pathogenic"
        state["reasoning"] = f"Very Strong + supporting: {criteria}"
    elif len(criteria) >= 1:
        state["final_class"] = "Likely Pathogenic"
        state["reasoning"] = f"Moderate evidence: {criteria}"
    elif "BA1" in criteria:
        state["final_class"] = "Benign"
        state["reasoning"] = "Популяционный полиморфизм"
    else:
        state["final_class"] = "VUS"
        state["reasoning"] = "Недостаточно данных"
    return state

def agent_report_generator(state: AgentState) -> AgentState:
    """Агент Agent-Medical Report Generator: формирование отчёта."""
    # Здесь вызывается LLM (GigaChat / YandexGPT / Llama-3)
    # для синтеза связного текста заключения.
    state["reasoning"] += "\n[LLM-синтез клинического заключения...]"
    return state

# --- Построение графа ---
def build_acmg_graph() -> StateGraph:
    graph = StateGraph(AgentState)
    graph.add_node("vep_clinvar", agent_vep_clinvar)
    graph.add_node("rag", agent_rag)
    graph.add_node("acmg_reasoning", agent_acmg_reasoning)
    graph.add_node("report", agent_report_generator)

    graph.set_entry_point("vep_clinvar")
    graph.add_edge("vep_clinvar", "rag")
    graph.add_edge("rag", "acmg_reasoning")
    graph.add_edge("acmg_reasoning", "report")
    graph.add_edge("report", END)
    return graph.compile()

# --- Точка входа для UI ---
def run_variant_analysis(variant: Dict) -> AgentState:
    graph = build_acmg_graph()
    initial_state: AgentState = {
        "variant": variant,
        "clinvar_status": "",
        "vep_consequence": "",
        "rag_context": [],
        "acmg_criteria": [],
        "final_class": "",
        "reasoning": "",
        "conflict_flag": False,
    }
    return graph.invoke(initial_state)
