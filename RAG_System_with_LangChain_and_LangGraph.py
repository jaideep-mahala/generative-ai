import os
import json
from typing import List

import matplotlib.pyplot as plt
import networkx as nx
from typing_extensions import TypedDict

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import START, StateGraph


class State(TypedDict):
    question: str
    context: List[Document]
    answer: str


CUSTOM_PROMPT = """
You are an advanced assistant. Use the context to answer. If insufficient info, say so clearly.

Question: {question}

Context:
{context}

Answer:
"""


def load_documents(base_dir: str) -> list[Document]:
    knowledge_base_path = os.path.join(base_dir, "knowledge_base.json")
    with open(knowledge_base_path, "r", encoding="utf-8") as file:
        knowledge_items = json.load(file)

    return [Document(page_content=item["text"]) for item in knowledge_items]


def build_graph():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    local_docs = load_documents(base_dir)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    all_splits = text_splitter.split_documents(local_docs)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
    vector_store = InMemoryVectorStore(embeddings)
    vector_store.add_documents(all_splits)

    llm = ChatOpenAI(model="gpt-4.1", temperature=0.3)

    def retrieve(state: State):
        retrieved_docs = vector_store.similarity_search(state["question"], k=5)
        return {"context": retrieved_docs}

    def generate(state: State):
        docs_content = "\n\n".join(doc.page_content for doc in state["context"])
        prompt_filled = CUSTOM_PROMPT.format(
            question=state["question"],
            context=docs_content,
        )
        response = llm.invoke([{"role": "user", "content": prompt_filled}])
        return {"answer": response.content}

    def classify(state: State):
        is_advanced = "advanced" in state["question"].lower()
        return {"question": state["question"]}

    def refine(state: State):
        refined_answer = (
            state["answer"]
            + "\n\n[Refined for clarity and completeness]"
        )
        return {"answer": refined_answer}

    graph_builder = StateGraph(State).add_sequence(
        [classify, retrieve, generate, refine]
    )
    graph_builder.add_edge(START, "classify")
    graph = graph_builder.compile()
    return graph_builder, graph


def visualize_langgraph_clean(graph_builder):
    graph = nx.DiGraph()
    for node_name in graph_builder.nodes:
        graph.add_node(node_name)
    for source, target in graph_builder.edges:
        graph.add_edge(source, target)

    try:
        position = nx.nx_agraph.graphviz_layout(graph, prog="dot")
    except Exception:
        position = nx.spring_layout(graph, seed=42, k=1.2)

    node_styles = {
        "__start__": {"color": "#666666", "size": 3500},
        "classify": {"color": "#56c2ff", "size": 3300},
        "retrieve": {"color": "#75ff90", "size": 3300},
        "generate": {"color": "#ff8888", "size": 3300},
        "refine": {"color": "#b996fa", "size": 3500},
    }
    node_colors = [
        node_styles.get(node, {"color": "#cccccc"})["color"]
        for node in graph.nodes()
    ]
    node_sizes = [
        node_styles.get(node, {"size": 2700})["size"]
        for node in graph.nodes()
    ]

    nx.draw_networkx_nodes(
        graph,
        position,
        node_color=node_colors,
        node_size=node_sizes,
        edgecolors="#303030",
        alpha=0.93,
    )
    nx.draw_networkx_edges(
        graph,
        position,
        arrows=True,
        arrowstyle="-",
        arrowsize=25,
        width=3,
        edge_color="#555",
        alpha=0.75,
        connectionstyle="arc3,rad=0.08",
    )
    nx.draw_networkx_labels(
        graph,
        position,
        font_size=17,
        font_weight="bold",
        font_family="sans-serif",
    )

    plt.title("LangGraph Workflow", fontsize=18, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.axis("off")
    plt.show()


def main():
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. "
            "Set it in the environment before running this script."
        )

    graph_builder, graph = build_graph()
    visualize_langgraph_clean(graph_builder)

    print("RAG system is ready. Type 'exit' to quit.")

    while True:
        question = input("Enter your question: ")
        if question.lower() in ("exit", "quit", "stop"):
            print("Exiting program. Goodbye!")
            break

        response = graph.invoke({"question": question})
        answer = response.get("answer", "No answer generated.")
        print("\nAnswer:\n")
        print(answer)
        print("\n" + "=" * 90 + "\n")


if __name__ == "__main__":
    main()
