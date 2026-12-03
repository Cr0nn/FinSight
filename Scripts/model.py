import os
import re
import gc
import csv
import time
from datetime import datetime
import torch
from llama_cpp import Llama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
import gradio as gr
from fastapi import FastAPI
import uvicorn


CHROMA_DIR = "d:/Diplom/finance_rag/data/chroma_db"
LOG_FILE_PATH = "d:/Diplom/finance_rag/data/experiments_log.csv"


GGUF_MODEL_PATH = "D:/Diplom/finance_rag/models/Qwen2.5-14B-Instruct-Q4_K_M.gguf"
MODEL_ID = "Qwen2.5-14B-Instruct-GGUF (Q4_K_M)"


GPU_LAYERS = 30



def ru_bm25_preprocess(text):
    return re.findall(r'[а-яёa-z0-9]+', text.lower())


def serialize_markdown_tables(chunk_text):

    lines = chunk_text.split("\n")
    out_lines = []
    current_headers = []
    
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(re.match(r'^[-:—\s]*$', c) for c in cells):
                continue
            if not current_headers or any(w in stripped.lower() for w in ["июня", "декабря", "итого", "201", "202"]):
                if len(cells) > 2 and not re.search(r'\d{3}\s\d{3}', stripped):
                    current_headers = [h if h else f"Кол.{idx+1}" for idx, h in enumerate(cells)]
                    out_lines.append(line)
                    continue
            if current_headers and len(cells) >= 2:
                row_title = cells[0]
                if len(cells) == 3 and cells[1] == "—":
                    last_col_name = current_headers[-1] if current_headers[-1] else "Значение"
                    out_lines.append(f"| {row_title} | {last_col_name}: {cells[2]} |")
                elif len(cells) == len(current_headers):
                    paired = [f"{current_headers[j]}: {cells[j]}" for j in range(1, len(cells)) if cells[j] not in ("", "—", "–")]
                    out_lines.append(f"| {row_title} | " + " | ".join(paired) + " |")
                else:
                    out_lines.append(line)
            else:
                out_lines.append(line)
        else:
            out_lines.append(line)
            
    return "\n".join(out_lines)


def compress_chunk_for_vram(chunk_text: str, max_chars: int = 1800) -> str:
    chunk_text = re.sub(r'^passage:\s*\[.*?\]\n?', '', chunk_text)

    if len(chunk_text) <= max_chars:
        return chunk_text
    lines = chunk_text.split("\n")
    kept = []
    char_count = 0
    for idx, line in enumerate(lines):
        is_important = (idx < 6) or any(k in line.lower() for k in ["итого", "всего", "выручка", "прибыль", "обязательст", "актив", "средств", "капитал", "затрат"])
        if is_important or char_count < max_chars:
            kept.append(line)
            char_count += len(line)
    return "\n".join(kept)



def classic_hybrid_and_rerank_search(
    query,
    top_k = 3,
):
   

    q_lower = query.lower()

    query_years = sorted(
        set(re.findall(r"20[1-3][0-9]", q_lower))
    )

    wants_half_year = any(
        w in q_lower
        for w in [
            "середин", "полугод", "полгода",
            "июн", "6м", "6 м", "шест"
        ]
    )

    target_period = "6М" if wants_half_year else "12М"


    def get_structural_priority(doc):
        doc_year = str(doc.metadata.get("year", ""))

        doc_period = (
            str(doc.metadata.get("period", ""))
            .upper()
            .replace("M", "М")
        )

        year_match = (
            doc_year in query_years if query_years else True
        )

        period_match = doc_period == target_period


        is_primary = is_true_primary_statement(
            doc.page_content,
            q_lower,
        )

        return year_match, period_match, is_primary


    dense_pool = []

    if query_years:
        by_year = {}

        for year in query_years:
            year_docs = vectorstore.similarity_search(
                f"query: {query}",
                k=20,
                filter={"year": str(year)},
            )


            for doc in year_docs:
                doc.page_content = serialize_markdown_tables(
                    doc.page_content
                )

            year_docs.sort(
                key=get_structural_priority,
                reverse=True,
            )

            by_year[year] = year_docs

        for i in range(8):
            for year in query_years:
                if i < len(by_year[year]):
                    dense_pool.append(by_year[year][i])

    else:
        dense_pool = vectorstore.similarity_search(
            f"query: {query}",
            k=20,
        )

        for doc in dense_pool:
            doc.page_content = serialize_markdown_tables(
                doc.page_content
            )

        dense_pool.sort(
            key=get_structural_priority,
            reverse=True,
        )


    bm25_retriever.k = 50

    sparse_pool = bm25_retriever.invoke(query)

    if query_years:
        year_filtered = [
            doc for doc in sparse_pool
            if str(doc.metadata.get("year", "")) in query_years
        ]

        sparse_pool = year_filtered or sparse_pool[:12]

    sparse_pool.sort(
        key=get_structural_priority,
        reverse=True,
    )

    candidate_pool = []
    seen = set()

    for doc in dense_pool + sparse_pool:
        doc.page_content = serialize_markdown_tables(
            doc.page_content
        )

        dedup_key = (
            doc.page_content,
            str(doc.metadata.get("company", "")),
            str(doc.metadata.get("year", "")),
            str(doc.metadata.get("period", "")),
            str(doc.metadata.get("page", "")),
        )

        if dedup_key not in seen:
            seen.add(dedup_key)
            candidate_pool.append(doc)

    if not candidate_pool:
        return []


    pairs = []

    for doc in candidate_pool:
        clean_text = re.sub(
            r"^passage:\s*\[.*?\]\s*",
            "",
            doc.page_content,
            count=1,
            flags=re.DOTALL,
        )

        pairs.append([query, clean_text])

    scores = reranker.predict(
        pairs,
        batch_size=4,
        show_progress_bar=False,
    )


    wants_total = any(
        w in q_lower
        for w in ["общ", "совокуп", "всего", "итог"]
    )

    evaluated_docs = []

    for doc, score in zip(candidate_pool, scores):
        year_match, period_match, is_primary = (
            get_structural_priority(doc)
        )

        raw_content = doc.page_content.lower()
        has_itogo_row = "итого" in raw_content

        bonus = 0.0

        if query_years:
            bonus += 0.20 if year_match else -0.20

        bonus += 0.15 if period_match else -0.20
        bonus += 0.25 if is_primary else -0.15

        if wants_total:
            bonus += (
                0.30 if has_itogo_row else -0.20
            )

        final_score = float(score) + bonus

        evaluated_docs.append((doc, final_score))

    evaluated_docs.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    return [
        doc
        for doc, score in evaluated_docs[:max(1, int(top_k))]
    ]



def get_db_catalog_summary(vectorstore):
    data = vectorstore._collection.get(include=["metadatas"])
    metadatas = data.get("metadatas", [])
    catalog = {}
    for m in metadatas:
        if not m:
            continue
        comp = m.get("company", "Неизвестно")
        year = m.get("year", "Неизвестно")
        period = str(m.get("period", "")).replace("M", "М")
        entry = f"{year}({period})"
        catalog.setdefault(comp, set()).add(entry)
        
    summary_lines = []
    for comp, reports in catalog.items():
        sorted_reports = ", ".join(sorted(list(reports)))
        summary_lines.append(f"{comp} [МСФО: {sorted_reports}]")
    return "; ".join(summary_lines) if summary_lines else "Метаданные не размечены"


def log_experiment_to_csv(row_data):
    os.makedirs(os.path.dirname(LOG_FILE_PATH), exist_ok=True)
    file_exists = os.path.isfile(LOG_FILE_PATH)
    fieldnames = [
        "timestamp", "model_id", "memory_mode", "window_size", 
        "history_turns_sent", "temperature", "top_k_chunks", "search_engine",
        "prompt_tokens", "output_tokens", "vram_allocated_gb", "exec_time_sec",
        "system_prompt", "user_query", "model_answer", "retrieved_sources"
    ]
    with open(LOG_FILE_PATH, mode="a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_data)


embeddings = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-large",
    model_kwargs={'device': 'cpu'}
)
vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
db_catalog_info = get_db_catalog_summary(vectorstore)

db_data = vectorstore._collection.get(include=["documents", "metadatas"])
all_docs = [
    Document(page_content=serialize_markdown_tables(doc), metadata=meta) 
    for doc, meta in zip(db_data["documents"], db_data["metadatas"])
]
bm25_retriever = BM25Retriever.from_documents(all_docs, preprocess_func=ru_bm25_preprocess)

reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cpu", max_length=384)

llm = Llama(
    model_path=GGUF_MODEL_PATH,
    n_gpu_layers=GPU_LAYERS, 
    n_ctx=8192,               
    n_batch=512,              
    flash_attn=True,          
    verbose=False,
    
)





def is_true_primary_statement(text, query_lower):

    t = re.sub(r'^passage:\s*\[.*?\]\n?', '', text).lower()
    if "|" not in t:
        return False

    t_clean = re.sub(r'\s+', ' ', t.replace("|", " "))


    is_notes_page = (
        ("примечания к консолидированной" in t_clean or "примечания к промежуточной" in t_clean)
        and "прилагаемые примечания" not in t_clean
    )
    if is_notes_page:
        return False


    notes_disclosures = [
        "неконтролирующих акционеров",
        "неконтролирующей долей",
        "быстринск",
        "сегментная информация",
        "отчетные сегменты",
        "связанным сторонам",
        "связанными сторонами"
    ]
    if any(marker in t_clean for marker in notes_disclosures):
        if "консолидированный отчет о прибылях" not in t_clean and "консолидированный отчет о совокупном" not in t_clean:
            return False

    is_pnl = ("выручка" in t_clean and "валовая прибыль" in t_clean) or (
        "консолидированный отчет о прибылях" in t_clean
    )
    is_bs = ("внеоборотные активы" in t_clean and "оборотные активы" in t_clean) or (
        "консолидированный отчет о финансовом положении" in t_clean
    )
    is_cf = ("консолидированный отчет о движении денежных средств" in t_clean) or (
        "операционной деятельности" in t_clean and (
            "до изменений в оборотном капитале" in t_clean
            or "налог на прибыль уплаченный" in t_clean
            or "проценты уплаченные" in t_clean
            or "инвестиционной деятельности" in t_clean
        )
    )

    if is_cf and not is_pnl:
        wants_cash_flow = any(w in query_lower for w in [
            "денеж", "поток", "операцион", "инвестицион", "финансов", "оддс", "эквивалент"
        ])
        if not wants_cash_flow:
            return False

    return is_pnl or is_bs or is_cf


def hybrid_and_rerank_search(query, top_k = 3, confidence_threshold = 0.75):
    q_lower = query.lower()
    query_years = sorted(list(set(re.findall(r'20[1-3][0-9]', q_lower))))
    
    wants_half = any(w in q_lower for w in ["середин", "полугод", "полгода", "июн", "6м", "6 м", "шест"])
    wants_full = any(w in q_lower for w in ["конец", "конце", "весь", "годов", "за год", "12м", "12 м"])
    
    target_periods = set()
    if wants_half:
        target_periods.add("6М")
    if wants_full:
        target_periods.add("12М")
    if not target_periods:
        target_periods.add("12М")
        

    expected_targets = set()
    if query_years:
        for y in query_years:
            for p in target_periods:
                expected_targets.add((y, p))

    def get_structural_priority(doc) -> tuple:
        doc_year = str(doc.metadata.get("year", ""))
        doc_period = str(doc.metadata.get("period", "")).upper().replace("M", "М")
        
        year_match = (doc_year in query_years) if query_years else True
        period_match = (doc_period in target_periods)
        is_primary = is_true_primary_statement(doc.page_content, q_lower)
        
        return (year_match, period_match, is_primary)


    dense_pool = []
    if query_years:
        by_year = {}
        for y in query_years:
            year_docs = vectorstore.similarity_search(
                f"query: {query}",
                k=20,
                filter={"year": str(y)}
            )
            for d in year_docs:
                d.page_content = serialize_markdown_tables(d.page_content)
            year_docs.sort(key=get_structural_priority, reverse=True)
            by_year[y] = year_docs
            
        for i in range(8):
            for y in query_years:
                if i < len(by_year[y]):
                    dense_pool.append(by_year[y][i])
    else:
        dense_pool = vectorstore.similarity_search(f"query: {query}", k=20)
        for d in dense_pool:
            d.page_content = serialize_markdown_tables(d.page_content)
        dense_pool.sort(key=get_structural_priority, reverse=True)


    bm25_retriever.k = 50
    sparse_pool = bm25_retriever.invoke(query)
    if query_years:
        sparse_pool = [d for d in sparse_pool if str(d.metadata.get("year", "")) in query_years] or sparse_pool[:12]
    sparse_pool.sort(key=get_structural_priority, reverse=True)


    req_targets_count = max(1, len(expected_targets)) if expected_targets else 1
    step1_k = max(2, req_targets_count)
    step2_k = max(4, req_targets_count * 2)
    
    waves = [
        dense_pool[:step1_k] + sparse_pool[:step1_k],          
        dense_pool[step1_k:step2_k] + sparse_pool[step1_k:step2_k], 
        dense_pool[step2_k:step2_k+4] + sparse_pool[step2_k:step2_k+4] 
    ]

    seen = set()
    evaluated_docs = []

    for step_idx, wave in enumerate(waves, 1):
        new_candidates = []
        for d in wave:
            if d.page_content not in seen:
                seen.add(d.page_content)
                new_candidates.append(d)
                
        if not new_candidates:
            continue

        pairs = []
        for doc in new_candidates:
            clean_text = re.sub(r'^passage:\s*\[.*?\]\n?', '', doc.page_content)
            pairs.append([query, clean_text])
            
        scores = reranker.predict(pairs, batch_size=4, show_progress_bar=False)

        for doc, score in zip(new_candidates, scores):
            year_match, period_match, is_primary = get_structural_priority(doc)
            
            wants_total = any(w in q_lower for w in ["общ", "совокуп", "всего", "итого"])
            has_itogo_row = "итого" in doc.page_content.lower()
            
            bonus = 0.0
            if query_years:
                bonus += 0.20 if year_match else -0.20
            bonus += 0.15 if period_match else -0.20
            bonus += 0.25 if is_primary else -0.15
            
            if wants_total:
                bonus += 0.30 if has_itogo_row else -0.20
            
            evaluated_docs.append((doc, float(score) + bonus))

        evaluated_docs.sort(key=lambda x: x[1], reverse=True)
        best_doc, best_score = evaluated_docs[0]


        has_target_years = True
        if expected_targets:
            matched_targets = {
                (str(d.metadata.get("year", "")), str(d.metadata.get("period", "")).upper().replace("M", "М"))
                for d, sc in evaluated_docs
                if sc >= confidence_threshold * 0.6
            }
            has_target_years = expected_targets.issubset(matched_targets)

        if best_score >= confidence_threshold and has_target_years:
            break


    limit_k = min(int(top_k), len(expected_targets) + 1) if expected_targets else int(top_k)
    
    final_docs = []
    used_contents = set()
    

    if expected_targets:
        for ey, ep in expected_targets:
            for doc, sc in evaluated_docs:
                dy = str(doc.metadata.get("year", ""))
                dp = str(doc.metadata.get("period", "")).upper().replace("M", "М")
                if dy == ey and dp == ep and doc.page_content not in used_contents:
                    final_docs.append(doc)
                    used_contents.add(doc.page_content)
                    break  


    for doc, sc in evaluated_docs:
        if len(final_docs) >= limit_k:
            break

        if doc.page_content not in used_contents and sc >= max(confidence_threshold * 0.6, best_score - 0.15):
            final_docs.append(doc)
            used_contents.add(doc.page_content)

    return final_docs



def run_rag_experiment_stream(
    query,
    chat_history,
    memory_mode,
    window_size,
    temperature,
    top_k,
    system_prompt_template
):
    if not query.strip():
        yield chat_history, "Введите вопрос.", "Нет данных" 
        return

    start_time = time.time()
    # docs = hybrid_and_rerank_search(query, top_k=int(top_k))
    docs = classic_hybrid_and_rerank_search(
    query,
    top_k=int(top_k),
)
    
    if docs:
        context_parts = []
        sources_short = []
        for i, d in enumerate(docs, 1):
            comp = d.metadata.get('company', 'Н/Д')
            yr = d.metadata.get('year', 'Н/Д')
            per = d.metadata.get('period', 'Н/Д')
            page = d.metadata.get('page', 'Н/Д')
            compressed_text = compress_chunk_for_vram(d.page_content, max_chars=1800)
            context_parts.append(
                f"--- Фрагмент #{i} [Компания: {comp} | Год: {yr} | Период: {per} | Стр.: {page}] ---\n{compressed_text}"
            )
            sources_short.append(f"{yr}_{per}(p.{page})")
        context = "\n\n".join(context_parts)
        retrieved_sources_str = ", ".join(sources_short)
    else:
        context = "Релевантные фрагменты в базе данных не найдены."
        retrieved_sources_str = "None"

    final_system_prompt = system_prompt_template.replace("{catalog}", db_catalog_info)
    messages = [{"role": "system", "content": final_system_prompt}]
    
    if memory_mode == "Без памяти (Stateless)":
        active_history = []
    elif memory_mode == "Скользящее окно (Sliding Window)":
        active_history = chat_history[-int(window_size):] if int(window_size) > 0 else []
    else:
        active_history = chat_history
        
    for user_msg, bot_msg in active_history:
        messages.append({"role": "user", "content": user_msg})
        clean_bot_msg = re.sub(r'\n\n⚙️ \[.*$', '', bot_msg, flags=re.DOTALL)
        messages.append({"role": "assistant", "content": clean_bot_msg})
        
    messages.append({
        "role": "user", 
        "content": f"Найденные фрагменты из базы данных:\n{context}\n\nВопрос пользователя: {query} /no_think"
    })
    

    full_prompt_str = "\n".join([m["content"] for m in messages])
    input_tokens_len = len(llm.tokenize(full_prompt_str.encode("utf-8")))
    
    chat_history.append((query, "⏳ *Анализ таблиц (движок llama.cpp)...*"))
    yield chat_history, context, f"⚡ Вход: ~{input_tokens_len} ток. Генерация..."
    

    stream = llm.create_chat_completion(
        messages=messages,
        max_tokens=512,
        temperature=float(temperature) if temperature > 0.01 else 0.0,
        stream=True,
    )
    
    partial_answer = ""
    for chunk in stream:
        delta = chunk["choices"][0]["delta"].get("content", "")
        if delta:
            partial_answer += delta
            chat_history[-1] = (query, partial_answer)
            yield chat_history, context, f"⚡ Вход: ~{input_tokens_len} ток. Генерация..."
            
    exec_time = time.time() - start_time
    output_tokens_len = len(llm.tokenize(partial_answer.encode("utf-8")))
    speed_tps = output_tokens_len / max(exec_time, 0.1)
    
    log_experiment_to_csv({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_id": MODEL_ID,
        "memory_mode": memory_mode,
        "window_size": int(window_size) if memory_mode == "Скользящее окно (Sliding Window)" else "N/A",
        "history_turns_sent": len(active_history),
        "temperature": temperature,
        "top_k_chunks": int(top_k),
        "search_engine": "BM25 + Dense E5 + Reranker + llama.cpp GGUF",
        "prompt_tokens": input_tokens_len,
        "output_tokens": output_tokens_len,
        "vram_allocated_gb": f"GPU_LAYERS={GPU_LAYERS}",
        "exec_time_sec": round(exec_time, 2),
        "system_prompt": final_system_prompt.replace("\n", " "),
        "user_query": query,
        "model_answer": partial_answer.replace("\n", " "),
        "retrieved_sources": retrieved_sources_str
    })
    
    final_display = (
        f"{partial_answer}\n\n"
        f"[{exec_time:.2f} сек. ({speed_tps:.1f} ток/с) | Вход: {input_tokens_len} ток. | "
        f"Выход: {output_tokens_len} ток. | Слоев на GPU: {GPU_LAYERS}/48]"
    )
    chat_history[-1] = (query, final_display)
    
    diagnostics_text = (
        f"Модель: {MODEL_ID} (Движок: llama.cpp + FlashAttention)\n"
        f"Слоев на GPU: {GPU_LAYERS} из 48 | Скорость: {speed_tps:.1f} токенов/сек\n"
        f"Ретривер: Гибридный (BM25 + E5) + Reranker\n"
        f"Температура: {temperature} | Извлечено чанков (k): {top_k}\n"
        f"Токены (Prompt / Output): {input_tokens_len} / {output_tokens_len}"
    )
    
    yield chat_history, context, diagnostics_text


app = FastAPI(title="Finance RAG Research Lab")

with gr.Blocks(theme="soft", title="Financial RAG System") as demo:
    gr.Markdown("## Анализ финансовой отчетности и RAG-система")
    
    with gr.Row():
        with gr.Column(scale=6):
            chatbot = gr.Chatbot(label="Диалог", height=480)
            
            with gr.Row():
                query_input = gr.Textbox(
                    lines=2, 
                    placeholder="Введите вопрос по финансовой отчетности...", 
                    label="Запрос",
                    scale=4
                )
                submit_btn = gr.Button("Отправить", variant="primary", scale=1)
                
            clear_btn = gr.Button("Очистить историю")
            
            with gr.Accordion("Параметры поиска и генерации", open=False):
                with gr.Row():
                    memory_mode_radio = gr.Radio(
                        choices=[
                            "Без памяти (Stateless)", 
                            "Скользящее окно (Sliding Window)", 
                            "Весь диалог (Full History)"
                        ],
                        value="Без памяти (Stateless)",
                        label="Режим памяти"
                    )
                    window_slider = gr.Slider(
                        minimum=1, maximum=10, step=1, value=3, 
                        label="Размер окна"
                    )
                with gr.Row():
                    temp_slider = gr.Slider(
                        minimum=0.01, maximum=1.0, step=0.05, value=0.1, 
                        label="Температура"
                    )
                    topk_slider = gr.Slider(
                        minimum=1, maximum=8, step=1, value=3, 
                        label="Количество фрагментов (k)"
                    )
                    
            with gr.Accordion("Системный промпт", open=False):
                with gr.Row():
                    btn_p1 = gr.Button("1. Baseline", size="sm")
                    btn_p2 = gr.Button("2. Strict Grounding", size="sm")
                    btn_p3 = gr.Button("3. Reverse Verification", size="sm")
                sys_prompt_box = gr.Textbox(
                    lines=6, 
                    label="Шаблон промпта"
                )

        with gr.Column(scale=5):
            diag_box = gr.Textbox(label="Телеметрия запроса", lines=6, interactive=False)
            context_box = gr.Textbox(
                label="Извлеченный контекст из базы данных", 
                lines=26, 
                interactive=False
            )

    inputs_list = [
        query_input, chatbot, memory_mode_radio, window_slider, 
        temp_slider, topk_slider, sys_prompt_box
    ]
    outputs_list = [chatbot, context_box, diag_box]
    
    submit_btn.click(
        fn=run_rag_experiment_stream, 
        inputs=inputs_list, 
        outputs=outputs_list,
        api_name=False
    ).then(lambda: "", outputs=query_input, api_name=False)
    
    query_input.submit(
        fn=run_rag_experiment_stream, 
        inputs=inputs_list, 
        outputs=outputs_list,
        api_name=False
    ).then(lambda: "", outputs=query_input, api_name=False)
    
    clear_btn.click(lambda: ([], "", "История очищена."), outputs=outputs_list, api_name=False)

app = FastAPI(title="Finance RAG Research Lab")
app = gr.mount_gradio_app(app, demo, path="/")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
