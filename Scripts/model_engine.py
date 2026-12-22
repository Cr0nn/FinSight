import os
import re
import csv
import json
import time
from datetime import datetime
import numpy as np
from llama_cpp import Llama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

import config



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
                    paired = [
                        f"{current_headers[j]}: {cells[j]}"
                        for j in range(1, len(cells))
                        if cells[j] not in ("", "—", "–")
                    ]
                    out_lines.append(f"| {row_title} | " + " | ".join(paired) + " |")
                else:
                    out_lines.append(line)
            else:
                out_lines.append(line)
        else:
            out_lines.append(line)

    return "\n".join(out_lines)


def compress_chunk_for_vram(chunk_text, max_chars = 4000):
    chunk_text = re.sub(r'^passage:\s*\[.*?\]\n?', '', chunk_text)
    if len(chunk_text) <= max_chars:
        return chunk_text
    lines = chunk_text.split("\n")
    kept = []
    char_count = 0
    for idx, line in enumerate(lines):
        is_important = (idx < 6) or any(
            k in line.lower()
            for k in ["итого", "всего", "выручка", "прибыль", "обязательст", "актив", "средств", "капитал", "затрат"]
        )
        if is_important or char_count < max_chars:
            kept.append(line)
            char_count += len(line)
    return "\n".join(kept)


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
        catalog.setdefault(comp, set()).add(f"{year}({period})")

    summary_lines = []
    for comp, reports in catalog.items():
        summary_lines.append(f"{comp} [МСФО: {', '.join(sorted(list(reports)))}]")
    return "; ".join(summary_lines) if summary_lines else "Метаданные не размечены"


def log_experiment_to_csv(row_data):
    os.makedirs(os.path.dirname(config.LOG_FILE_PATH), exist_ok=True)
    file_exists = os.path.isfile(config.LOG_FILE_PATH)
    fieldnames = [
        "timestamp", "model_id", "search_engine", "waves_used",
        "matrix_cells", "prompt_tokens", "output_tokens",
        "exec_time_sec", "user_query", "model_answer", "retrieved_sources"
    ]
    with open(config.LOG_FILE_PATH, mode="a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_data)


class FinanceRAGEngine:
    def __init__(self):
        print("Инициализация эмбеддингов (CPU) и ChromaDB")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.vectorstore = Chroma(
            persist_directory=config.CHROMA_DIR,
            embedding_function=self.embeddings,
        )
        self.db_catalog_info = get_db_catalog_summary(self.vectorstore)


        db_data = self.vectorstore._collection.get(include=["documents", "metadatas"])
        all_docs = [
            Document(page_content=serialize_markdown_tables(doc), metadata=meta)
            for doc, meta in zip(db_data["documents"], db_data["metadatas"])
        ]
        self.bm25_retriever = BM25Retriever.from_documents(
            all_docs, preprocess_func=ru_bm25_preprocess
        )

        print("Загрузка и векторизация каталога показателей компании")
        self.metrics_catalog = []
        self.catalog_embeddings = None
        if os.path.exists(config.CATALOG_PATH):
            with open(config.CATALOG_PATH, "r", encoding="utf-8") as f:
                self.metrics_catalog = json.load(f)
            if self.metrics_catalog:
                passages = [f"passage: {item['display_name']}" for item in self.metrics_catalog]
                self.catalog_embeddings = np.array(
                    self.embeddings.embed_documents(passages), dtype=np.float32
                )

        else:
            print("Каталог метрик не найден, поиск будет работать без привязки к каталогу.")

        print("Загрузка реранкера на CPU")
        self.reranker = CrossEncoder(config.RERANKER_MODEL_NAME, device="cpu", max_length=384)

        print("Загрузка модели")
        self.llm = Llama(
            model_path=config.GGUF_MODEL_PATH,
            n_gpu_layers=config.GPU_LAYERS,
            n_ctx=config.LLM_N_CTX,
            n_batch=config.LLM_N_BATCH,
            flash_attn=True,
            verbose=False,
        )
        print("Готово к работе")

    def decompose_query(self, query):
        messages = [
            {"role": "system", "content": config.DECOMPOSER_SYSTEM_PROMPT},
            {"role": "user", "content": f'Вопрос: "{query}" /no_think'},
        ]
        prompt_str = "\n".join(m["content"] for m in messages)
        decomposer_tokens = len(self.llm.tokenize(prompt_str.encode("utf-8")))

        try:
            resp = self.llm.create_chat_completion(
                messages=messages,
                max_tokens=256,
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            raw_json = resp["choices"][0]["message"]["content"].strip()
            decomposer_tokens += len(self.llm.tokenize(raw_json.encode("utf-8")))

            match = re.search(r'\{.*\}', raw_json, flags=re.DOTALL)
            parsed = json.loads(match.group(0) if match else raw_json)
            targets = parsed.get("targets", [])
        except Exception:
            targets = []

        regex_years = sorted(set(re.findall(r'20[1-3][0-9]', query)))
        clean_targets = []
        for t in targets:
            raw_m = str(t.get("raw_metric", "")).strip()
            if not raw_m:
                continue
            years = [str(y) for y in t.get("years", []) if re.match(r'^20[1-3][0-9]$', str(y))]
            if not years and regex_years:
                years = regex_years
            periods = [
                str(p).upper().replace("M", "М")
                for p in t.get("periods", ["12М"])
                if str(p).upper().replace("M", "М") in ("6М", "12М")
            ] or ["12М"]
            clean_targets.append({
                "raw_metric": raw_m,
                "years": years,
                "periods": periods,
                "is_detail": bool(t.get("is_detail", False)),
            })

        return clean_targets, decomposer_tokens

    def match_metric_in_catalog(self, raw_metric, score_threshold = 0.35):
        if not self.metrics_catalog or self.catalog_embeddings is None:
            return None

        q_vec = np.array(self.embeddings.embed_query(f"query: {raw_metric}"), dtype=np.float32)
        sims = self.catalog_embeddings @ q_vec
        top_indices = np.argsort(sims)[::-1][:10]

        candidates = [self.metrics_catalog[i] for i in top_indices]
        pairs = [[raw_metric, c["display_name"]] for c in candidates]
        scores = self.reranker.predict(pairs, batch_size=10, show_progress_bar=False)

        best_idx = int(np.argmax(scores))
        if float(scores[best_idx]) >= score_threshold:
            best_item = candidates[best_idx].copy()
            best_item["match_score"] = float(scores[best_idx])
            return best_item
        return None

    def adaptive_matrix_wave_search(
        self,
        query: str,
        max_waves: int = 3,
        confidence_threshold: float = 0.65,
    ):
        targets, decomposer_tokens = self.decompose_query(query)

        matrix_cells = []
        for t in targets:
            matched = None if t["is_detail"] else self.match_metric_in_catalog(t["raw_metric"])
            years_list = t["years"] if t["years"] else [None]
            for y in years_list:
                for p in t["periods"]:
                    matrix_cells.append({
                        "raw_metric": t["raw_metric"],
                        "matched_name": matched["raw_name"] if matched else None,
                        "section": matched["section"] if (matched and matched["match_score"] >= 0.70) else None,
                        "year": y,
                        "period": p,
                        "covered": False,
                        "best_doc": None,
                        "best_score": -999.0,
                        "seen_ids": set(),
                    })

        if not matrix_cells:
            matrix_cells.append({
                "raw_metric": query,
                "matched_name": None,
                "section": None,
                "year": None,
                "period": "12М",
                "covered": False,
                "best_doc": None,
                "best_score": -999.0,
                "seen_ids": set(),
            })

        waves_used = 0
        for wave in range(1, max_waves + 1):
            uncovered = [c for c in matrix_cells if not c["covered"]]
            if not uncovered:
                break
            waves_used = wave

            k_dense = 4 * wave
            k_bm25 = 8 * wave

            for cell in uncovered:
                metric_text = cell["raw_metric"]
                if cell["matched_name"] and cell["matched_name"].lower() not in metric_text.lower():
                    search_text = f"{metric_text} ({cell['matched_name']})"
                else:
                    search_text = metric_text

                sub_query = f"{search_text} {cell['year'] or ''} {cell['period']}".strip()
                eval_query = f"{cell['raw_metric']} {cell['year'] or ''} {cell['period']}".strip()

                filters = []
                if cell["year"]:
                    filters.append({"year": str(cell["year"])})
                if wave == 1 and cell["section"]:
                    filters.append({"section": cell["section"]})

                chroma_filter = None
                if len(filters) == 1:
                    chroma_filter = filters[0]
                elif len(filters) > 1:
                    chroma_filter = {"$and": filters}

                dense_docs = self.vectorstore.similarity_search(
                    f"query: {sub_query}",
                    k=k_dense,
                    filter=chroma_filter,
                )
                for d in dense_docs:
                    d.page_content = serialize_markdown_tables(d.page_content)

                self.bm25_retriever.k = 40
                sparse_raw = self.bm25_retriever.invoke(sub_query)
                sparse_docs = []
                for d in sparse_raw:
                    if cell["year"] and str(d.metadata.get("year", "")) != str(cell["year"]):
                        continue
                    if wave == 1 and cell["section"] and d.metadata.get("section") != cell["section"]:
                        continue
                    sparse_docs.append(d)
                    if len(sparse_docs) >= k_bm25:
                        break

                new_candidates = []
                for d in dense_docs + sparse_docs:
                    dedup_key = (
                        str(d.metadata.get("year", "")),
                        str(d.metadata.get("period", "")),
                        str(d.metadata.get("page", "")),
                        d.page_content[:120],
                    )
                    if dedup_key not in cell["seen_ids"]:
                        cell["seen_ids"].add(dedup_key)
                        new_candidates.append(d)

                if not new_candidates:
                    continue

                pairs = [
                    [eval_query, re.sub(r'^passage:\s*\[.*?\]\n?', '', d.page_content)]
                    for d in new_candidates
                ]
                scores = self.reranker.predict(pairs, batch_size=4, show_progress_bar=False)

                for doc, raw_score in zip(new_candidates, scores):
                    doc_period = str(doc.metadata.get("period", "")).upper().replace("M", "М")
                    doc_sec = doc.metadata.get("section", "")
                    doc_metrics_str = str(doc.metadata.get("metrics_str", "")).lower()

                    has_table = "|" in doc.page_content and bool(re.search(r'\d{2,}', doc.page_content))
                    topic_lower = str(doc.metadata.get("topic", "")).lower()
                    is_policy = "учетн" in topic_lower or "политик" in topic_lower

                    bonus = 0.0
                    bonus += 0.15 if doc_period == cell["period"] else -0.20
                    if cell["section"] and doc_sec == cell["section"]:
                        bonus += 0.20
                    if cell["matched_name"] and cell["matched_name"].lower() in doc_metrics_str:
                        bonus += 0.25
                    if has_table:
                        bonus += 0.15
                    if is_policy:
                        bonus -= 0.25

                    final_score = float(raw_score) + bonus
                    if final_score > cell["best_score"]:
                        cell["best_score"] = final_score
                        cell["best_doc"] = doc

                if cell["best_score"] >= confidence_threshold:
                    cell["covered"] = True

        final_docs = []
        seen_contents = set()
        for cell in matrix_cells:
            doc = cell["best_doc"]
            if doc and doc.page_content not in seen_contents:
                seen_contents.add(doc.page_content)
                final_docs.append(doc)

        debug_info = {
            "decomposer_tokens": decomposer_tokens,
            "waves_used": waves_used,
            "matrix_cells": matrix_cells,
        }
        return final_docs, debug_info

    def run_rag_stream(self, query, chat_history, show_sources):
        if not query.strip():
            yield chat_history, "", "Введите вопрос."
            return

        start_time = time.time()
        chat_history.append((query, "⏳ *Анализ отчётности МСФО...*"))
        yield chat_history, "", "⏳ Выполнение поиска по матрице покрытия..."

        docs, debug_info = self.adaptive_matrix_wave_search(query)

        if docs:
            context_parts = []
            sources_short = []
            for i, d in enumerate(docs, 1):
                src_file = d.metadata.get("source", "Н/Д")
                yr = d.metadata.get("year", "Н/Д")
                per = d.metadata.get("period", "Н/Д")
                sec = d.metadata.get("section", "Н/Д")
                page = d.metadata.get("page", "Н/Д")
                compressed_text = compress_chunk_for_vram(d.page_content, max_chars=4000)
                context_parts.append(
                    f"--- Фрагмент #{i} [Файл: {src_file} | Год: {yr} | Период: {per} | Раздел: {sec} | Стр.: {page}] ---\n{compressed_text}"
                )
                sources_short.append(f"[{src_file}, стр. {page}]")
            context = "\n\n".join(context_parts)
            retrieved_sources_str = " ".join(sources_short)
        else:
            context = "Релевантные фрагменты в базе данных не найдены."
            retrieved_sources_str = "Нет данных"

        final_system_prompt = config.SYSTEM_PROMPT_TEMPLATE.replace("{catalog}", self.db_catalog_info)
        messages = [
            {"role": "system", "content": final_system_prompt},
            {
                "role": "user",
                "content": f"Найденные фрагменты из базы данных:\n{context}\n\nВопрос пользователя: {query} /no_think",
            },
        ]

        full_prompt_str = "\n".join(m["content"] for m in messages)
        gen_input_tokens = len(self.llm.tokenize(full_prompt_str.encode("utf-8")))
        total_input_tokens = gen_input_tokens + debug_info["decomposer_tokens"]

        matrix_lines = []
        for c in debug_info["matrix_cells"]:
            status = "✅" if c["covered"] else "⚠️"
            m_label = c["matched_name"] or c["raw_metric"]
            sec_label = f"[{c['section']}] " if c["section"] else ""
            matrix_lines.append(
                f"{status} {sec_label}{m_label} | {c['year'] or 'Любой год'} ({c['period']}) -> score: {c['best_score']:.2f}"
            )
        matrix_summary = "\n".join(matrix_lines)

        yield chat_history, context, f"⚡ Волн: {debug_info['waves_used']} | Вход: ~{total_input_tokens} ток.\n{matrix_summary}"

        stream = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=512,
            temperature=0.0,
            stream=True,
        )

        partial_answer = ""
        for chunk in stream:
            delta = chunk["choices"][0]["delta"].get("content", "")
            if delta:
                partial_answer += delta
                chat_history[-1] = (query, partial_answer)
                yield chat_history, context, f"⚡ Генерация...\n{matrix_summary}"

        exec_time = time.time() - start_time
        output_tokens_len = len(self.llm.tokenize(partial_answer.encode("utf-8")))
        speed_tps = output_tokens_len / max(exec_time, 0.1)

        log_experiment_to_csv({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model_id": config.MODEL_ID,
            "search_engine": "Adaptive Matrix Wave v2",
            "waves_used": debug_info["waves_used"],
            "matrix_cells": len(debug_info["matrix_cells"]),
            "prompt_tokens": total_input_tokens,
            "output_tokens": output_tokens_len,
            "exec_time_sec": round(exec_time, 2),
            "user_query": query,
            "model_answer": partial_answer.replace("\n", " "),
            "retrieved_sources": retrieved_sources_str,
        })

        sources_block = f"\n\n> **Источники (векторная БД):** {retrieved_sources_str}" if show_sources else ""
        chat_history[-1] = (query, f"{partial_answer}{sources_block}")

        diagnostics_text = (
            f" Волн: {debug_info['waves_used']}/3 | Чанков: {len(docs)}\n"
            f"Время: {exec_time:.2f} с ({speed_tps:.1f} ток/с) | Вход: {total_input_tokens} ток. "
            f"(парсер: {debug_info['decomposer_tokens']}) | Выход: {output_tokens_len} ток.\n"
            f"--- Матрица покрытия (M x T) ---\n{matrix_summary}"
        )

        yield chat_history, context, diagnostics_text
