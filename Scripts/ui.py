import gradio as gr
from portfolio import kpi_html, build_portfolio, generate_portfolio_rationale

CUSTOM_CSS = """

.gradio-container {
    max-width: 1440px !important;
    margin: 0 auto !important;
}


.app-header {
    padding: 4px 0 12px 0;
    border-bottom: 1px solid #1f2937;
    margin-bottom: 8px;
}
.app-header h2 {
    margin: 0;
    font-size: 20px;
    font-weight: 600;
    color: #f3f4f6;
    letter-spacing: -0.2px;
}
.app-header p {
    margin: 4px 0 0 0;
    font-size: 13px;
    color: #9ca3af;
}

.tab-nav {
    border-bottom: 1px solid #1f2937 !important;
    gap: 6px !important;
}
.tab-nav button {
    background-color: transparent !important;
    color: #9ca3af !important;
    border: 1px solid transparent !important;
    border-bottom: none !important;
    border-radius: 8px 8px 0 0 !important;
    padding: 10px 18px !important;
    font-weight: 500 !important;
    transition: all 0.15s ease;
}
.tab-nav button:hover {
    color: #f3f4f6 !important;
    background-color: #111827 !important;
}
.tab-nav button.selected {
    background-color: #111827 !important;
    color: #f9fafb !important;
    border: 1px solid #1f2937 !important;
    border-bottom: 2px solid #3b82f6 !important;
    font-weight: 600 !important;
}


.sidebar-col {
    background-color: #111827 !important;
    border: 1px solid #1f2937 !important;
    border-radius: 12px !important;
    padding: 16px !important;
}

.workspace-col {
    background-color: #111827 !important;
    border: 1px solid #1f2937 !important;
    border-radius: 12px !important;
    padding: 18px !important;
}


.status-card {
    background-color: #0b0f19;
    border: 1px solid #1f2937;
    border-radius: 8px;
    padding: 12px;
    font-size: 13px;
    color: #d1d5db;
    line-height: 1.9;
}
.status-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: #10b981;
    box-shadow: 0 0 6px #10b981;
    margin-right: 8px;
}


.kpi-card {
    background-color: #0b0f19;
    border: 1px solid #1f2937;
    border-radius: 10px;
    padding: 14px 12px;
    text-align: left;
}
.kpi-title {
    font-size: 12px;
    font-weight: 500;
    color: #9ca3af;
    margin-bottom: 6px;
}
.kpi-value {
    font-size: 20px;
    font-weight: 700;
    color: #f9fafb;
    letter-spacing: -0.3px;
}


.rationale-box {
    background-color: #0b0f19 !important;
    border: 1px solid #1f2937 !important;
    border-left: 3px solid #3b82f6 !important;
    border-radius: 8px !important;
    padding: 14px 16px !important;
    font-size: 14px;
    color: #e5e7eb !important;
    margin-top: 8px !important;
}
"""


def build_dark_fintech_theme():
    return gr.themes.Base(
        primary_hue=gr.themes.colors.blue,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    ).set(
        body_background_fill="#0b0f19",
        body_background_fill_dark="#0b0f19",
        body_text_color="#e5e7eb",
        body_text_color_dark="#e5e7eb",
        body_text_color_subdued="#9ca3af",
        body_text_color_subdued_dark="#9ca3af",
        block_background_fill="#111827",
        block_background_fill_dark="#111827",
        block_border_color="#1f2937",
        block_border_color_dark="#1f2937",
        block_border_width="1px",
        block_label_background_fill="#111827",
        block_label_background_fill_dark="#111827",
        block_label_text_color="#9ca3af",
        block_label_text_color_dark="#9ca3af",
        block_title_text_color="#d1d5db",
        block_title_text_color_dark="#d1d5db",
        input_background_fill="#0b0f19",
        input_background_fill_dark="#0b0f19",
        input_border_color="#374151",
        input_border_color_dark="#374151",
        input_border_color_focus="#3b82f6",
        input_border_color_focus_dark="#3b82f6",
        panel_background_fill="#111827",
        panel_background_fill_dark="#111827",
        panel_border_color="#1f2937",
        panel_border_color_dark="#1f2937",
        border_color_primary="#1f2937",
        border_color_primary_dark="#1f2937",
        button_primary_background_fill="#2563eb",
        button_primary_background_fill_dark="#2563eb",
        button_primary_background_fill_hover="#1d4ed8",
        button_primary_background_fill_hover_dark="#1d4ed8",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        button_secondary_background_fill="#1f2937",
        button_secondary_background_fill_dark="#1f2937",
        button_secondary_background_fill_hover="#374151",
        button_secondary_background_fill_hover_dark="#374151",
        button_secondary_text_color="#e5e7eb",
        button_secondary_text_color_dark="#e5e7eb",
        table_even_background_fill="#111827",
        table_even_background_fill_dark="#111827",
        table_odd_background_fill="#0f1523",
        table_odd_background_fill_dark="#0f1523",
        table_border_color="#1f2937",
        table_border_color_dark="#1f2937",
    )


def create_interface(engine):

    theme = build_dark_fintech_theme()
    app_title = "Автоматизированная система фундаментального анализа финансового рынка и динамического формирования инвестиционного портфеля"

    with gr.Blocks(theme=theme, css=CUSTOM_CSS, title=app_title) as demo:
        gr.HTML(
            f'<div class="app-header">'
            f'<h2>{app_title}</h2>'

            f'</div>'
        )

        with gr.Tabs():
            with gr.Tab("Диалог с LLM"):
                with gr.Row():
                    # Левая панель
                    with gr.Column(scale=2, elem_classes=["sidebar-col"]):
                        gr.Markdown("#### Настройки вывода")
                        show_sources_cb = gr.Checkbox(
                            label="Указывать отчёт (источник)",
                            value=True,
                        )
                        gr.Markdown("#### Статус системы")
                        gr.HTML(
                            '<div class="status-card">'
                            '<div><span class="status-dot"></span><b>Локальная LLM:</b> активна</div>'
                            '<div><span class="status-dot"></span><b>База знаний:</b> активна</div>'
                            '</div>'
                        )
                        clear_btn = gr.Button("Очистить диалог", variant="secondary")


                    with gr.Column(scale=7, elem_classes=["workspace-col"]):
                        gr.Markdown("### Диалог с моделью (анализ отчётности МСФО)")
                        chatbot = gr.Chatbot(
                            label="",
                            height=480,
                            show_label=False,
                            bubble_full_width=False,
                        )
                        with gr.Row():
                            query_input = gr.Textbox(
                                lines=2,
                                placeholder="Задайте вопрос по финансовой отчётности или параметрам портфеля...",
                                show_label=False,
                                scale=5,
                            )
                            submit_btn = gr.Button("Отправить", variant="primary", scale=1)

                        with gr.Accordion("Телеметрия и извлечённый контекст (для отладки)", open=False):
                            diag_box = gr.Textbox(label="Телеметрия и матрица покрытия", lines=6, interactive=False)
                            context_box = gr.Textbox(label="Извлечённый контекст", lines=12, interactive=False)

            with gr.Tab("Формирование портфеля"):
                with gr.Row():
                    with gr.Column(scale=2, elem_classes=["sidebar-col"]):
                        gr.Markdown("#### Параметры портфеля")
                        capital_input = gr.Number(
                            label="Сумма инвестиций (руб.):",
                            value=500000,
                            precision=0,
                        )
                        horizon_dd = gr.Dropdown(
                            label="Горизонт инвестирования:",
                            choices=["6 месяцев", "12 месяцев", "24 месяца", "36 месяцев"],
                            value="12 месяцев",
                        )
                        max_risk_input = gr.Textbox(
                            label="Предельный уровень риска (σ):",
                            value="18,0 %",
                        )
                        max_mdd_input = gr.Textbox(
                            label="Макс. допустимая просадка (MDD):",
                            value="15,0 %",
                        )
                        sectors_cb = gr.CheckboxGroup(
                            label="Пул активов (отрасли):",
                            choices=[
                                "Финансовый сектор",
                                "Нефтегазовый сектор",
                                "IT и телекоммуникации",
                                "Металлургия и добыча",
                            ],
                            value=[
                                "Финансовый сектор",
                                "Нефтегазовый сектор",
                                "IT и телекоммуникации",
                            ],
                        )
                        build_portfolio_btn = gr.Button("Сформировать портфель", variant="primary")

                    with gr.Column(scale=7, elem_classes=["workspace-col"]):
                        with gr.Row():
                            gr.Markdown("### Оптимальный инвестиционный портфель (модель Марковица)")
                            rationale_btn = gr.Button("Сформировать обоснование LLM", variant="secondary", size="sm", scale=0)

                        with gr.Row():
                            kpi_return = gr.HTML(kpi_html("Ожидаемая доходность", "—"))
                            kpi_vol = gr.HTML(kpi_html("Волатильность (риск)", "—"))
                            kpi_sharpe = gr.HTML(kpi_html("Коэффициент Шарпа", "—"))
                            kpi_mdd = gr.HTML(kpi_html("Макс. просадка (MDD)", "—"))

                        gr.Markdown("#### Структура активов и распределение капитала")
                        portfolio_table = gr.Dataframe(
                            headers=["Тикер", "Эмитент", "Отрасль", "Доля, %", "Лотов, шт.", "Сумма, руб."],
                            datatype=["str", "str", "str", "str", "number", "str"],
                            interactive=False,
                            row_count=5,
                        )

                        rationale_md = gr.Markdown(
                            value=(
                                "**Аналитическое обоснование структуры портфеля (сформировано LLM на основе отчётов МСФО):**\n\n"
                                "*Нажмите «Сформировать обоснование LLM» после расчёта портфеля.*"
                            ),
                            elem_classes=["rationale-box"],
                        )

        chat_outputs = [chatbot, context_box, diag_box]

        submit_btn.click(
            fn=engine.run_rag_stream,
            inputs=[query_input, chatbot, show_sources_cb],
            outputs=chat_outputs,
            api_name=False,
        ).then(lambda: "", outputs=query_input, api_name=False)

        query_input.submit(
            fn=engine.run_rag_stream,
            inputs=[query_input, chatbot, show_sources_cb],
            outputs=chat_outputs,
            api_name=False,
        ).then(lambda: "", outputs=query_input, api_name=False)

        clear_btn.click(lambda: ([], "", "История очищена."), outputs=chat_outputs, api_name=False)

        build_portfolio_btn.click(
            fn=build_portfolio,
            inputs=[capital_input, horizon_dd, max_risk_input, max_mdd_input, sectors_cb],
            outputs=[kpi_return, kpi_vol, kpi_sharpe, kpi_mdd, portfolio_table],
            api_name=False,
        )

        rationale_btn.click(
            fn=lambda: generate_portfolio_rationale(engine),
            inputs=[],
            outputs=[rationale_md],
            api_name=False,
        )

    return demo