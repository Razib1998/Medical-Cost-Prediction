import gradio as gr
import pandas as pd
import pickle

# Load your trained pipeline
with open("medical_gb_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

def predict_cost(age, sex, bmi, children, smoker, region):
    # IMPORTANT: match training categories exactly (usually lowercase in insurance.csv)
    row = {
        "age": int(age),
        "sex": sex,                 # "male"/"female"
        "bmi": float(bmi),
        "children": int(children),
        "smoker": smoker,           # "yes"/"no"
        "region": region            # "southeast"/"southwest"/"northwest"/"northeast"
    }
    input_df = pd.DataFrame([row])
    pred = model.predict(input_df)[0]
    return f"Predicted Medical Cost: {pred:,.2f}$"

def clear_inputs():
    # Return default values in same order as components
    return 18, "male", 16.8, 0, "no", "southeast", ""

css = """
.gradio-container {
  background:
    radial-gradient(circle at 15% 20%, rgba(37,99,235,0.85) 0%, rgba(11,18,32,0.92) 45%, rgba(5,8,20,0.96) 100%),
    url("https://i.ibb.co/LzzdfThN/bg-image.jpg");
  background-size: cover;
  background-position: center;
  background-attachment: fixed;
  font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial;
  overflow: visible !important;
}

/* ======= Main Frame ======= */
#frame {
  max-width: 1180px;
  margin: 22px auto !important;
  padding: 0 !important;
  border-radius: 18px;
  background: rgba(255,255,255,0.06);
  border: 1px solid rgba(255,255,255,0.10);
  box-shadow: 0 22px 70px rgba(0,0,0,0.40);
  backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px);
  overflow: visible !important; /* dropdown fix */
}

/* ======= Hero Header ======= */
#hero {
  padding: 18px 22px 16px 22px;
  border-radius: 18px 18px 0 0;
  background: linear-gradient(135deg, rgba(59,130,246,0.30), rgba(168,85,247,0.18));
  border-bottom: 1px solid rgba(255,255,255,0.10);
}
#hero h1 {
  margin: 0;
  color: rgba(255,255,255,0.95);
  font-size: 30px;
  letter-spacing: 0.2px;
}
#hero p {
  margin: 8px 0 0 0;
  color: rgba(255,255,255,0.75);
  font-size: 14px;
}

/* ======= Section Headers ======= */
.section-pill {
  margin: 14px 0 12px 0;
  padding: 12px 14px;
  border-radius: 16px;
  background: rgba(255,255,255,0.06);
  border: 1px solid rgba(255,255,255,0.10);
  color: rgba(255,255,255,0.90);
  font-weight: 700;
  display: flex;
  gap: 10px;
  align-items: center;
}

/* ======= Cards ======= */
.card {
  border-radius: 16px;
  background: rgba(15, 23, 42, 0.55);
  border: 1px solid rgba(255,255,255,0.10);
  box-shadow: 0 14px 40px rgba(0,0,0,0.25);
  padding: 14px;
}

/* Sub-card title tag like the screenshot */
.tag {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 6px 10px;
  border-radius: 10px;
  background: rgba(99,102,241,0.35);
  border: 1px solid rgba(255,255,255,0.10);
  color: rgba(255,255,255,0.95);
  font-weight: 700;
  margin-bottom: 10px;
}

/* ======= Inputs styling ======= */
label, .gr-label {
  color: rgba(255,255,255,0.85) !important;
  font-weight: 650 !important;
}
input, textarea, select {
  border-radius: 12px !important;
}
.gr-input, .gr-box, .block {
  border-radius: 16px !important;
}

/* ======= Action Buttons ======= */
#btn-predict button {
  width: 100%;
  border-radius: 16px !important;
  padding: 16px 14px !important;
  font-weight: 800 !important;
  font-size: 16px !important;
  background: linear-gradient(135deg, #60a5fa, #a78bfa) !important;
  border: 1px solid rgba(255,255,255,0.12) !important;
  transition: transform 160ms ease, filter 160ms ease;
}
#btn-predict button:hover {
  transform: translateY(-1px) scale(1.01);
  filter: brightness(1.05);
}

#btn-clear button {
  width: 100%;
  border-radius: 16px !important;
  padding: 16px 14px !important;
  font-weight: 800 !important;
  font-size: 16px !important;
  background: rgba(255,255,255,0.08) !important;
  border: 1px solid rgba(255,255,255,0.12) !important;
  color: rgba(255,255,255,0.90) !important;
  transition: transform 160ms ease, filter 160ms ease;
}
#btn-clear button:hover {
  transform: translateY(-1px);
  filter: brightness(1.06);
}

/* ======= Output ======= */
#output-box textarea {
  border-radius: 16px !important;
  background: rgba(15, 23, 42, 0.55) !important;
  color: rgba(255,255,255,0.92) !important;
  border: 1px solid rgba(255,255,255,0.10) !important;
}

/* ======= DROPDOWN FIX (important) ======= */
#frame, #content, .card {
  overflow: visible !important;
}

/* Try to force menu above everything */
.gradio-container .gr-dropdown .options,
.gradio-container .gradio-dropdown-menu,
.gradio-container [role="listbox"] {
  z-index: 99999 !important;
}

/* Small responsive spacing */
@media (max-width: 900px) {
  #hero h1 { font-size: 22px; }
}

.gradio-container,
#frame,
#content,
.card {
  transform: none !important;
  filter: none !important;
}

/* Keep your glass look without breaking popovers (optional):
   If you used backdrop-filter on big wrappers, it can also cause issues in some browsers.
   Comment this out if you really want blur and it doesn't break positioning for you. */
#frame {
  backdrop-filter: none !important;
  -webkit-backdrop-filter: none !important;
}

/* Make sure dropdown menu is always on top */
.gradio-container [role="listbox"],
.gradio-container .gr-dropdown .options,
.gradio-container .gradio-dropdown-menu {
  z-index: 999999 !important;
}
"""

with gr.Blocks(css=css, theme=gr.themes.Soft()) as app:
    with gr.Column(elem_id="frame"):
        gr.HTML("""
        <div id="hero">
          <h1>🩺  Medical Cost Dashboard</h1>
          <p>Predict medical insurance charges.</p>
        </div>
        """)

        with gr.Row(elem_id="content"):
            # LEFT: Inputs
            with gr.Column(scale=7):
                gr.HTML('<div class="section-pill">🧾 User Information</div>')
                with gr.Column(elem_classes=["card"]):
                    gr.HTML('<div class="tag">👤 Basic Details</div>')
                    with gr.Row():
                        sex = gr.Radio(["male", "female"], value="male", label="Sex")
                        age = gr.Number(label="Age", value=18, precision=0)

                    with gr.Row():
                        bmi = gr.Number(label="BMI", value=16.8)
                        children = gr.Number(label="Children", value=0, precision=0)

                    with gr.Row():
                        smoker = gr.Radio(["no", "yes"], value="no", label="Smoker")
                        region = gr.Dropdown(
                            ["southeast", "southwest", "northwest", "northeast"],
                            value="southeast",
                            label="Region"
                        )

            # RIGHT: Actions + Output
            with gr.Column(scale=5):
                gr.HTML('<div class="section-pill">⚙️ Actions</div>')
                with gr.Column(elem_classes=["card"]):
                    predict_btn = gr.Button("✨ Predict Medical Cost", elem_id="btn-predict")
                    clear_btn = gr.Button("🧹 Clear Inputs", elem_id="btn-clear")

                gr.HTML('<div style="height:12px"></div>')
                gr.HTML('<div class="section-pill">📊 Prediction Output</div>')
                with gr.Column(elem_classes=["card"]):
                    output = gr.Textbox(
                        label="Result",
                        value="",
                        lines=3,
                        elem_id="output-box",
                        placeholder="Your prediction will appear here..."
                    )

        # Wire buttons
        predict_btn.click(
            fn=predict_cost,
            inputs=[age, sex, bmi, children, smoker, region],
            outputs=[output]
        )

        clear_btn.click(
            fn=clear_inputs,
            inputs=[],
            outputs=[age, sex, bmi, children, smoker, region, output]
        )

app.launch()
