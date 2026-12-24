"""Serve the existing Gradio form and API in one Uvicorn process."""

import gradio as gr
from fastapi.responses import RedirectResponse

from src.api.main import app
from src.ui.app import demo


@app.get("/ui", include_in_schema=False)
def ui_root():
    # Relative redirect preserves HTTPS behind Azure and Gradio's asset base.
    return RedirectResponse("/ui/")


gr.mount_gradio_app(
    app,
    demo,
    path="/ui",
    ssr_mode=False,
    run_history=False,
    footer_links=[],
    show_error=False,
    enable_monitoring=False,
    blocked_paths=["/app/model", "/app/src"],
    max_file_size="1mb",
)
