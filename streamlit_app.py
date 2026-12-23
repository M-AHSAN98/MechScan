import io
import json
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from matplotlib.figure import Figure
from reportlab.lib import colors as rl_colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None
    genai_types = None

import detector

# ===========================================================================
# PAGE CONFIG & CONSTANTS
# ===========================================================================
st.set_page_config(page_title="MechScan", page_icon="🔍", layout="wide")

GEMINI_MODEL = "gemini-2.5-flash"
IRRELEVANT_TOKEN = "__IRRELEVANT__"

THEMES = {
    "light": {
        "BG": "#F4F5FA", "CARD": "#FFFFFF", "PURPLE": "#6D5BD0",
        "TEXT": "#2D2F45", "MUTED": "#7A7E9A", "GREEN": "#2ECC71", "DEFECT": "#E5484D",
    },
    "dark": {
        "BG": "#181A24", "CARD": "#232636", "PURPLE": "#6D5BD0",
        "TEXT": "#F1F2F8", "MUTED": "#9BA0B8", "GREEN": "#2ECC71", "DEFECT": "#FF6B8B",
    },
}

LANGUAGES = [
    "English", "Urdu", "Arabic", "Hindi", "Chinese (Simplified)",
    "Spanish", "French", "German", "Japanese", "Korean",
    "Russian", "Portuguese", "Turkish", "Persian", "Bengali", "Italian",
]

FAQS = [
    ("What image formats are supported?",
     "MechScan accepts .jpg, .jpeg, and .png photos. For best results, place one dark mechanical part on a plain white background with even lighting."),
    ("How is Rust Percentage calculated?",
     "The app converts part pixels to HSV colour space and counts orange and reddish-brown pixels inside the outline. Above the limit (default 5.0%), it flags Rusty Object Found."),
    ("Why was a clean bolt flagged as deformed?",
     "Circularity measures how close a shape is to a circle (1.00 = perfect circle). Long bolts naturally score lower than round washers. Lower Minimum Circularity in the sidebar when inspecting bolts."),
    ("How do I export a PDF report?",
     "After running an inspection, click Export PDF Report to download a formatted report with both images, metrics, and the chart."),
]

SYSTEM_PROMPT = """You are Smokey, the built-in assistant of MechScan, a web app that inspects photos of mechanical parts (bolts, washers, gears) for surface rust and shape defects.

You may ONLY talk about:
- What MechScan does and how it works.
- How to use the app (uploading .jpg/.jpeg/.png photos, running inspection, reading results and graphs, exporting PDF reports, settings, dark mode, translation).
- Photo guidelines (one part per photo, plain white background, even lighting).
- What Rust Percentage, Circularity Score, Pass and Defect Detected mean.
- Basic troubleshooting (e.g., why rectangular bolts get flagged).

Rules:
- If the user's message is NOT about MechScan, reply with ONLY __IRRELEVANT__ and nothing else.
- Answer in plain text only, under 90 words."""


def get_api_key():
    try:
        key = st.secrets["GEMINI_API_KEY"]
        if key:
            return str(key).strip()
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "").strip()


# ===========================================================================
# SESSION STATE
# ===========================================================================
if "theme" not in st.session_state:
    st.session_state.theme = "light"
if "history" not in st.session_state:
    st.session_state.history = []
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! I'm Smokey. Ask me anything about using MechScan, photo tips, or your results."}
    ]

t = THEMES[st.session_state.theme]

# Clean custom CSS matching your MechScan palette
st.markdown(f"""
<style>
    .stApp {{ background-color: {t["BG"]}; color: {t["TEXT"]}; }}
    section[data-testid="stSidebar"] {{ background-color: {t["PURPLE"]}; }}
    section[data-testid="stSidebar"] * {{ color: #FFFFFF !important; }}
    .mech-card {{
        background-color: {t["CARD"]};
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 14px;
    }}
    .mech-muted {{ color: {t["MUTED"]}; font-size: 0.9rem; margin-bottom: 2px; }}
    .mech-value {{ color: {t["TEXT"]}; font-size: 1.08rem; font-weight: 600; margin-bottom: 10px; }}
</style>
""", unsafe_allow_html=True)


# ===========================================================================
# HELPERS (connect to detector.py)
# ===========================================================================
def clean_overlay(image, contour, defects, rust_mask):
    out = image.copy()
    x, y, w, h = cv2.boundingRect(contour)
    thickness = max(2, round(3 * max(out.shape[:2]) / 1000))
    red, green = (77, 72, 229), (113, 204, 46)  # BGR
    if defects:
        spots, _ = cv2.findContours(rust_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_spot = getattr(detector, "MIN_SPOT_AREA", 20)
        spots = [s for s in spots if cv2.contourArea(s) >= min_spot]
        cv2.drawContours(out, spots, -1, red, max(1, thickness // 2))
    cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), red if defects else green, thickness)
    return out


def make_chart(rust, circ, rust_limit, circ_min, theme_dict):
    fig = Figure(figsize=(8, 2.2), dpi=120, facecolor=theme_dict["CARD"], layout="constrained")
    left, right = fig.subplots(1, 2)
    configs = [
        (left, "Rust percentage", rust, rust_limit, "Limit", "{:.1f}%",
         max(rust_limit * 2, (rust or 0) * 1.25, 1.0), rust is None or rust <= rust_limit),
        (right, "Circularity score", circ, circ_min, "Minimum", "{:.2f}",
         max(1.0, (circ or 0) * 1.05), circ is None or circ >= circ_min),
    ]
    for ax, title_txt, val, lim, lbl, fmt, xmax, ok in configs:
        ax.set_facecolor(theme_dict["CARD"])
        ax.barh(0, xmax, height=0.38, color=theme_dict["BG"])
        if val is not None:
            ax.barh(0, val, height=0.38, color=theme_dict["PURPLE"] if ok else theme_dict["DEFECT"])
            inside = val / xmax > 0.85
            ax.text(val - xmax * 0.015 if inside else val + xmax * 0.015, 0,
                    fmt.format(val), va="center", ha="right" if inside else "left",
                    color="white" if inside else theme_dict["TEXT"], fontsize=9)
        ax.vlines(lim, -0.3, 0.3, color=theme_dict["TEXT"], linestyle=(0, (3, 3)), linewidth=1.2)
        ax.text(lim, 0.36, f"{lbl} {fmt.format(lim)}", ha="center", va="bottom",
                color=theme_dict["MUTED"], fontsize=8.5)
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.5, 0.8)
        ax.set_yticks([])
        ax.set_title(title_txt, loc="left", fontsize=10, color=theme_dict["TEXT"])
        ax.tick_params(axis="x", colors=theme_dict["MUTED"], labelsize=8, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    return fig


def build_pdf_bytes(source, annotated, result, filename):
    buf = io.BytesIO()
    margin = 18 * mm
    page_w = A4[0] - 2 * margin - 12
    purple = rl_colors.HexColor("#6D5BD0")
    muted = rl_colors.HexColor("#7A7E9A")
    text = rl_colors.HexColor("#2D2F45")

    title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=20, leading=26, textColor=purple)
    meta = ParagraphStyle("meta", fontName="Helvetica", fontSize=10, leading=14, textColor=muted)
    label = ParagraphStyle("label", fontName="Helvetica", fontSize=10, leading=14, textColor=muted)
    value = ParagraphStyle("value", fontName="Helvetica", fontSize=11, leading=15, textColor=text)
    caption = ParagraphStyle("caption", parent=meta, fontSize=9, alignment=1)

    defects = result["defects"]
    status_colour = "#E5484D" if defects else "#2ECC71"
    status = "Defect Detected" if defects else "Pass"
    rows = [
        ("Inspection Status", f'<font color="{status_colour}">{status}</font>'),
        ("Rust Percentage", f'{result["rust"]:.1f}%'),
        ("Circularity Score", f'{result["circ"]:.2f}'),
        ("Detected Issues", ", ".join(defects) if defects else "None"),
        ("Inspection Date & Time", result["time"]),
        ("File", filename.replace("&", "&amp;")),
    ]
    details = Table([[Paragraph(k, label), Paragraph(v, value)] for k, v in rows],
                    colWidths=[48 * mm, page_w - 48 * mm])
    details.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
    ]))

    def img_flow(cv_img, max_w, max_h):
        h, w = cv_img.shape[:2]
        scale = min(max_w / w, max_h / h)
        _, png = cv2.imencode(".png", cv_img)
        return RLImage(io.BytesIO(png.tobytes()), width=w * scale, height=h * scale)

    half = page_w / 2 - 4 * mm
    pictures = Table([[
        [img_flow(source, half, 75 * mm), Spacer(1, 4), Paragraph("Uploaded image", caption)],
        [img_flow(annotated, half, 75 * mm), Spacer(1, 4), Paragraph("Inspection result", caption)],
    ]], colWidths=[page_w / 2] * 2)
    pictures.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                  ("ALIGN", (0, 0), (-1, -1), "CENTER")]))

    fig = make_chart(result["rust"], result["circ"], result["rust_limit"], result["circ_min"], THEMES["light"])
    gbuf = io.BytesIO()
    fig.savefig(gbuf, format="png", dpi=180, facecolor="#FFFFFF")
    gbuf.seek(0)

    story = [
        Paragraph("MechScan Inspection Report", title),
        Paragraph(datetime.now().strftime("Generated %d %b %Y, %H:%M"), meta),
        Spacer(1, 12), details, Spacer(1, 16), pictures, Spacer(1, 16),
        RLImage(gbuf, width=page_w, height=page_w * 2.2 / 8),
    ]
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=margin, rightMargin=margin,
                      topMargin=margin, bottomMargin=margin,
                      title="MechScan Inspection Report").build(story)
    buf.seek(0)
    return buf.getvalue()


# ===========================================================================
# SIDEBAR (Settings, Theme Toggle, Language, History)
# ===========================================================================
with st.sidebar:
    st.markdown("## MechScan")
    if st.button("Toggle Light / Dark", use_container_width=True):
        st.session_state.theme = "dark" if st.session_state.theme == "light" else "light"
        st.rerun()

    selected_lang = st.selectbox("Language (Smokey)", LANGUAGES, index=0)
    st.markdown("---")
    st.markdown("### Settings")
    rust_limit = st.number_input("Maximum rust (%)", 0.0, 100.0, float(detector.MAX_RUST_PERCENT), 0.5)
    circ_min = st.number_input("Minimum circularity", 0.0, 1.0, float(detector.MIN_CIRCULARITY), 0.05)
    detector.MAX_RUST_PERCENT = rust_limit
    detector.MIN_CIRCULARITY = circ_min

    if st.session_state.history:
        st.markdown("---")
        st.markdown("### History")
        for item in reversed(st.session_state.history[-5:]):
            st.caption(f'{item["file"]} — {item["status"]} ({item["rust"]:.1f}%)')


# ===========================================================================
# MAIN HEADER & UPLOAD
# ===========================================================================
head_col, time_col = st.columns([3, 1])
with head_col:
    st.title("MechScan")
with time_col:
    st.caption(datetime.now().strftime("%A, %d %B %Y  %H:%M"))

uploaded = st.file_uploader(
    "Upload a part photo (.jpg, .jpeg, .png — one dark part on a plain white background)",
    type=["jpg", "jpeg", "png"],
)

latest_result = None
source_image = None

if uploaded is not None:
    data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
    source_image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    col_img, col_res = st.columns([2, 1])
    if source_image is None:
        st.error("Could not read this image file.")
    else:
        with st.spinner("Running inspection..."):
            contour = detector.detect_part(source_image)
            if contour is None:
                with col_img:
                    st.image(cv2.cvtColor(source_image, cv2.COLOR_BGR2RGB), use_container_width=True)
                with col_res:
                    st.warning("No part detected. Try a single dark part on a plain white background.")
            else:
                defects, rust, circ, rust_mask = detector.inspect_part(source_image, contour)
                shown = clean_overlay(source_image, contour, defects, rust_mask)
                when = datetime.now().strftime("%d %b %Y, %H:%M:%S")
                latest_result = {
                    "defects": defects,
                    "rust": rust,
                    "circ": circ,
                    "rust_limit": rust_limit,
                    "circ_min": circ_min,
                    "time": when,
                    "annotated": shown,
                }
                # Avoid duplicate history entries on reruns
                if not st.session_state.history or st.session_state.history[-1]["file"] != uploaded.name:
                    st.session_state.history.append({
                        "file": uploaded.name,
                        "status": "Defect Detected" if defects else "Pass",
                        "rust": rust,
                        "circ": circ,
                    })

                with col_img:
                    st.image(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB), use_container_width=True)

                with col_res:
                    status_text = "Defect Detected" if defects else "Pass"
                    status_color = t["DEFECT"] if defects else t["GREEN"]
                    issues_text = "<br>".join(defects) if defects else "None"
                    st.markdown(f"""
                    <div class="mech-card">
                        <h4 style="margin-top:0; color:{t['TEXT']};">Inspection Results</h4>
                        <div class="mech-muted">Inspection Status</div>
                        <div class="mech-value" style="color:{status_color};">{status_text}</div>
                        <div class="mech-muted">Rust Percentage</div>
                        <div class="mech-value">{rust:.1f}%</div>
                        <div class="mech-muted">Circularity Score</div>
                        <div class="mech-value">{circ:.2f}</div>
                        <div class="mech-muted">Detected Issues</div>
                        <div class="mech-value">{issues_text}</div>
                        <div class="mech-muted">Inspection Date & Time</div>
                        <div class="mech-value">{when}</div>
                    </div>
                    """, unsafe_allow_html=True)

                    pdf_data = build_pdf_bytes(source_image, shown, latest_result, uploaded.name)
                    st.download_button(
                        "Export PDF Report",
                        data=pdf_data,
                        file_name=f"MechScan_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )

# ===========================================================================
# METRICS GRAPH
# ===========================================================================
st.markdown("### Metrics")
fig = make_chart(
    latest_result["rust"] if latest_result else None,
    latest_result["circ"] if latest_result else None,
    rust_limit, circ_min, t,
)
st.pyplot(fig, use_container_width=True)

# ===========================================================================
# EXPANDABLE FAQS
# ===========================================================================
st.markdown("### Frequently Asked Questions")
faq_search = st.text_input("Search FAQs", placeholder="Type a keyword (e.g., rust, bolt, PDF)")
for q, a in FAQS:
    if not faq_search or faq_search.lower() in q.lower() or faq_search.lower() in a.lower():
        with st.expander(q):
            st.write(a)

# ===========================================================================
# SMOKEY AI CHATBOT
# ===========================================================================
st.markdown("---")
st.markdown("### Smokey Assistant")
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

prompt = st.chat_input("Ask Smokey about MechScan...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    api_key = get_api_key()
    if genai is None:
        st.warning("google-genai is not installed.")
    elif not api_key:
        st.warning("GEMINI_API_KEY is missing. Add it in Streamlit App Settings → Secrets.")
    else:
        try:
            client = genai.Client(api_key=api_key)
            state_note = f"\nReply in {selected_lang}."
            if latest_result:
                state_note += (
                    f"\nCurrent result: {'Defect Detected' if latest_result['defects'] else 'Pass'}, "
                    f"rust {latest_result['rust']:.1f}%, circularity {latest_result['circ']:.2f}."
                )
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=genai_types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT + state_note,
                    temperature=0.3,
                    max_output_tokens=300,
                    thinking_config=genai_types.ThinkingConfig(thinking_budget=0),
                ),
            )
            reply_text = (response.text or "").strip()
            if IRRELEVANT_TOKEN in reply_text:
                st.warning("This content is irrelevant.")
                # Remove the irrelevant user question from chat history
                st.session_state.messages.pop()
            elif reply_text:
                st.session_state.messages.append({"role": "assistant", "content": reply_text})
                with st.chat_message("assistant"):
                    st.write(reply_text)
        except Exception as exc:
            st.error(f"Smokey couldn't reach Gemini: {exc}")
