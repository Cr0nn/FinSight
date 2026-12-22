import gradio as gr
from fastapi import FastAPI
import uvicorn

from model_engine import FinanceRAGEngine
from ui import create_interface


def create_app():
    rag_engine = FinanceRAGEngine()
    demo = create_interface(rag_engine)

    app = FastAPI(title="Finance RAG & Portfolio Lab")
    app = gr.mount_gradio_app(app, demo, path="/")
    return app


if __name__ == "__main__":
    app = create_app()
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
