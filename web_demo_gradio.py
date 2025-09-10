# web_demo_gradio.py (minimal changes)
import gradio as gr
from run_demo import main as run_main

def query_movie(uid, movie_title):
    # uid optional; movie_title optional
    try:
        uid_val = int(uid) if uid else None
    except:
        uid_val = None
    import io, sys
    buf = io.StringIO()
    old = sys.stdout
    sys.stdout = buf
    try:
        run_main(user_id=uid_val, movie_name=movie_title, topk=10)
    finally:
        sys.stdout = old
    return buf.getvalue()

iface = gr.Interface(
    fn=query_movie,
    inputs=[gr.Textbox(label="UserId (optional)"), gr.Textbox(label="Movie title (optional)")],
    outputs=gr.Textbox(label="Agent output"),
    title="MACRec Scratch — Demo (title input)"
)
if __name__ == "__main__":
    iface.launch()
