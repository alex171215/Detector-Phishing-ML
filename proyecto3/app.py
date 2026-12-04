"""
PhishGuard · Proyecto 3 — Red Neuronal vs Modelo Tradicional (Streamlit).

Amplía la app del RDA1: un solo formulario (la URL) y un botón que predice con
los DOS modelos a la vez y muestra los resultados lado a lado:
  • Modelo tradicional: SVM gaussiano (RBF)  → clase predicha.
  • Red neuronal Keras (32-16-1)             → clase predicha + probabilidad de predict().
  • Si ambos coinciden o no, y la tabla de métricas de prueba leída de models/metricas.json.

Esta app NO contiene lógica de Machine Learning: todo pasa por src/predictor.py,
que carga los archivos exportados desde el notebook (scaler.joblib,
modelo_tradicional.joblib, modelo_red.keras, metricas.json).

Ejecutar desde la carpeta proyecto3/:
    python -m streamlit run app.py
"""
import html as htmllib
import json
from datetime import datetime, timedelta, timezone

import streamlit as st

from src import config
from src.extractor import extract_features_from_url, normalizar_url
from src.predictor import (ETIQUETAS, cargar_red, cargar_scaler, cargar_tradicional,
                           estado_modelos, leer_metricas, predecir_dual, umbral_red)

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA
# ==============================================================================
st.set_page_config(
    page_title="PhishGuard · Red Neuronal vs SVM",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Navegación por Query Params (igual que en RDA1)
current_page = st.query_params.get("page", "analizar")
if isinstance(current_page, list):
    current_page = current_page[0]
if current_page not in ("analizar", "modelos", "ayuda"):
    current_page = "analizar"


def md(s: str):
    """Renderiza HTML en Streamlit sin que la indentación lo rompa."""
    clean = "\n".join(l.strip() for l in s.splitlines() if l.strip())
    st.markdown(clean, unsafe_allow_html=True)


def esc(x) -> str:
    return htmllib.escape(str(x))


# ==============================================================================
# 🎨 ESTILOS (mismo sistema visual del RDA1: azul #4687ff, navy #010e32, blanco)
# ==============================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
:root{
  --blue:#4687ff; --blue-d:#2f6fe8; --navy:#010e32; --ink:#010e32; --muted:#5b6478;
  --line:#e3e8f1; --soft:#f4f7fb; --ok:#0a8f5c; --bad:#d92d20; --ok-bg:#e8f7f0; --bad-bg:#fdecea;
}
html, body, .stApp, [class*="css"]{
  font-family:'Inter',-apple-system,'Segoe UI',Roboto,sans-serif !important;
  background:#fff !important; color:var(--ink) !important;
}
html{scroll-behavior:smooth;}
#MainMenu, header[data-testid="stHeader"], footer, div[data-testid="stToolbar"], div[data-testid="stDecoration"]{display:none !important;}
.block-container{padding:7.8rem 2.5rem 0 2.5rem !important; max-width:1240px !important;}

/* ---------- Barra superior de estado ---------- */
.pg-status{position:fixed;top:0;left:0;right:0;height:36px;background:var(--soft);border-bottom:1px solid var(--line);
  z-index:1000000;display:flex;align-items:center;justify-content:center;gap:12px;font-size:.8rem;color:var(--muted);padding:0 1rem;white-space:nowrap;overflow:hidden;}
.pg-status b{color:var(--ink);font-weight:600;}
.pg-dot{width:3px;height:3px;border-radius:50%;background:#aab3c5;}

/* ---------- Encabezado ---------- */
.pg-header{position:fixed;top:36px;left:0;right:0;height:68px;background:#fff;border-bottom:1px solid var(--line);
  z-index:999999;display:flex;align-items:center;padding:0 2.5rem;}
.pg-header-in{max-width:1240px;width:100%;margin:0 auto;display:flex;align-items:center;gap:35px;}
.pg-logo{display:flex;align-items:center;gap:10px;text-decoration:none !important;}
.pg-logo-ico{width:32px;height:32px;border-radius:9px;background:var(--blue);color:#fff;display:flex;align-items:center;justify-content:center;font-size:17px;}
.pg-logo-txt{font-size:1.25rem;font-weight:800;letter-spacing:-.5px;color:var(--ink) !important;}
.pg-nav{display:flex;gap:6px;align-items:center;}
.pg-nav a{padding:8px 14px;border-radius:8px;text-decoration:none !important;font-size:.95rem;font-weight:500;color:var(--ink) !important;transition:all .15s ease;}
.pg-nav a:hover{background:var(--soft);}
.pg-nav a.on{color:var(--blue) !important;font-weight:700;}
.pg-header-cta{margin-left:auto;display:flex;gap:10px;align-items:center;}
.pg-btn{display:inline-block;background:var(--blue);color:#fff !important;font-weight:700;font-size:.92rem;padding:9px 18px;border-radius:8px;text-decoration:none !important;}
.pg-btn:hover{background:var(--blue-d);}

/* ---------- Hero ---------- */
.hero-h1{font-size:2.6rem;font-weight:800;line-height:1.12;letter-spacing:-1.2px;margin:6px 0 22px;}
.hero-lbl{font-size:.95rem;font-weight:600;margin-bottom:8px;}
.stTextInput > div > div > input{background:#fff !important;color:var(--ink) !important;border:1.5px solid #cfd7e6 !important;
  border-radius:10px !important;padding:15px 16px !important;font-size:.98rem !important;font-family:'JetBrains Mono',monospace !important;}
.stTextInput > div > div > input:focus{border-color:var(--blue) !important;box-shadow:0 0 0 3px rgba(70,135,255,.18) !important;}
.stTextInput > div{border:none !important;}

/* Botones */
.stButton > button{border-radius:10px !important;font-weight:600 !important;transition:all .15s ease;}
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"]{
  background:var(--blue) !important;color:#fff !important;border:none !important;padding:14px 26px !important;font-size:1rem !important;font-weight:700 !important;}
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover{background:var(--blue-d) !important;}
.stButton > button[kind="secondary"], .stButton > button[data-testid="stBaseButton-secondary"]{
  background:#fff !important;color:var(--ink) !important;border:1.5px solid var(--line) !important;font-size:.82rem !important;padding:8px 10px !important;}
.stButton > button[kind="secondary"]:hover, .stButton > button[data-testid="stBaseButton-secondary"]:hover{border-color:var(--blue) !important;color:var(--blue) !important;}
.try-lbl{font-size:.85rem;color:var(--muted);margin:14px 0 6px;}

/* ---------- Tarjeta de resultado ---------- */
.res-card{border:1.5px solid var(--line);border-radius:20px;padding:26px;background:#fff;box-shadow:0 10px 30px rgba(1,14,50,.06);}
.res-banner{display:flex;align-items:center;gap:12px;padding:14px 16px;border-radius:12px;margin-bottom:18px;}
.res-banner.ok{background:var(--ok-bg);} .res-banner.bad{background:var(--bad-bg);}
.res-banner .ic{font-size:1.5rem;}
.res-banner .t{font-weight:800;font-size:1.1rem;} .res-banner.ok .t{color:var(--ok);} .res-banner.bad .t{color:var(--bad);}
.res-banner .s{font-size:.85rem;color:var(--muted);}
.meter{height:8px;border-radius:99px;background:var(--soft);overflow:hidden;margin:0 0 22px;}
.meter > div{height:100%;border-radius:99px;}
.res-grid{display:grid;grid-template-columns:1fr 1fr;gap:18px 24px;}
.f-lbl{font-size:.82rem;color:var(--muted);margin-bottom:3px;}
.f-val{font-size:1.02rem;font-weight:700;word-break:break-word;}
.f-val.ok{color:var(--ok);} .f-val.bad{color:var(--bad);} .f-val.blue{color:var(--blue);font-size:.9rem;}
.res-empty{border:1.5px dashed #cfd7e6;border-radius:20px;padding:40px 26px;text-align:center;color:var(--muted);}

/* ---------- Índice y secciones ---------- */
.toc{display:flex;flex-wrap:wrap;gap:10px;margin:56px 0 8px;padding:20px 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line);}
.toc a{text-decoration:none !important;color:var(--ink) !important;font-size:.9rem;font-weight:500;padding:7px 14px;border-radius:99px;background:var(--soft);}
.toc a:hover{color:var(--blue) !important;}
.sec{padding-top:48px;}
.sec h2{font-size:1.9rem;font-weight:800;letter-spacing:-.8px;margin:0 0 14px;}
.sec p{font-size:1rem;line-height:1.7;color:#2b3550;max-width:860px;}
.tbl{width:100%;border-collapse:collapse;margin-top:8px;border:1.5px solid var(--line);border-radius:14px;overflow:hidden;}
.tbl td{padding:18px 20px;border-bottom:1px solid var(--line);vertical-align:top;font-size:.96rem;line-height:1.6;color:#2b3550;}
.tbl tr:last-child td{border-bottom:none;}
.tbl td:first-child{width:28%;font-weight:700;color:var(--ink);background:var(--soft);}

/* CTA Banner */
.cta{margin-top:56px;background:var(--navy);border-radius:24px;padding:44px 48px;display:flex;align-items:center;justify-content:space-between;gap:30px;flex-wrap:wrap;}
.cta h3{color:#fff;font-size:1.7rem;font-weight:800;letter-spacing:-.6px;margin:0 0 8px;}
.cta p{color:#b8c3de;margin:0;font-size:1rem;}

.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:20px;margin-top:10px;}
.step{background:var(--soft);border-radius:16px;padding:24px;}
.step .n{width:34px;height:34px;border-radius:50%;background:var(--blue);color:#fff;font-weight:700;display:flex;align-items:center;justify-content:center;margin-bottom:14px;}
.step h4{margin:0 0 6px;font-size:1.05rem;font-weight:700;} .step p{margin:0;font-size:.93rem;color:var(--muted);line-height:1.6;}

details.faq{border-bottom:1px solid var(--line);padding:18px 0;max-width:900px;}
details.faq summary{cursor:pointer;font-weight:700;font-size:1.03rem;list-style:none;display:flex;justify-content:space-between;}
details.faq summary::after{content:"+";color:var(--blue);font-size:1.4rem;line-height:1;}
details.faq[open] summary::after{content:"–";}
details.faq p{margin:12px 0 0;color:#2b3550;line-height:1.7;font-size:.97rem;}

/* ---------- Modelos / Ayuda ---------- */
.pg-title{font-size:2.3rem;font-weight:800;letter-spacing:-1px;margin:6px 0 10px;}
.pg-sub{font-size:1.05rem;color:var(--muted);line-height:1.6;max-width:860px;margin-bottom:30px;}
.g2{display:grid;grid-template-columns:1fr 1fr;gap:22px;}
.g3{display:grid;grid-template-columns:repeat(3,1fr);gap:22px;}
.cmp{width:100%;border-collapse:collapse;border:1.5px solid var(--line);margin-top:8px;}
.cmp th{background:var(--navy);color:#fff;text-align:left;padding:12px 16px;font-size:.9rem;}
.cmp td{padding:14px 16px;border-bottom:1px solid var(--line);font-size:.95rem;}
.cmp td:first-child{font-weight:700;}
.card{background:#fff;border:1.5px solid var(--line);border-radius:18px;padding:28px;}
.card h3{margin:0 0 12px;font-size:1.25rem;font-weight:800;color:var(--blue);}
.card ul, .card ol{margin:0;padding-left:20px;line-height:1.8;color:#2b3550;font-size:.95rem;}
.card.alert{background:var(--bad-bg);border-color:#f6c9c4;} .card.alert h3{color:var(--bad);}
.card code{background:var(--soft);padding:2px 6px;border-radius:5px;font-size:.85em;}

/* ---------- Pie de página ---------- */
.foot{margin:80px -2.5rem 0;background:var(--soft);border-top:1px solid var(--line);padding:52px 2.5rem 30px;}
.foot-in{max-width:1240px;margin:0 auto;display:grid;grid-template-columns:1.3fr 1fr 1.6fr;gap:40px;}
.foot h5{margin:0 0 14px;font-size:.95rem;font-weight:700;}
.foot p, .foot li{font-size:.86rem;line-height:1.65;color:var(--muted);}
.foot ul{list-style:none;margin:0;padding:0;} .foot li{margin-bottom:8px;}
.foot .brand{font-size:1.25rem;font-weight:800;color:var(--ink);margin-bottom:10px;}
.foot-bottom{max-width:1240px;margin:36px auto 0;padding-top:20px;border-top:1px solid var(--line);font-size:.8rem;color:#8791a7;}

@media (max-width:900px){
  .block-container{padding:7.6rem 1.2rem 0 1.2rem !important;}
  .pg-header{padding:0 1rem;} .pg-header-in{gap:14px;} .pg-header-cta, .pg-logo-txt{display:none;}
  .pg-nav a{padding:8px 8px;font-size:.85rem;}
  .hero-h1{font-size:2rem;} .g2,.g3,.steps,.foot-in,.res-grid{grid-template-columns:1fr;}
  .cta{padding:30px 24px;} .foot{margin:60px -1.2rem 0;padding:40px 1.2rem 24px;}
  .pg-status{font-size:.72rem;}
}
/* ---------- Proyecto 3: comparación lado a lado ---------- */
.cons{display:flex;align-items:center;gap:14px;padding:16px 20px;border-radius:14px;margin:28px 0 18px;font-weight:700;font-size:1.02rem;}
.cons.ok{background:var(--ok-bg);color:var(--ok);border:1.5px solid #bfe6d3;}
.cons.warn{background:#fff6e5;color:#9a6200;border:1.5px solid #f3d9a4;}
.cons.na{background:var(--soft);color:var(--muted);border:1.5px solid var(--line);}
.cons .ic{font-size:1.5rem;} .cons small{display:block;font-weight:500;color:var(--muted);font-size:.85rem;margin-top:2px;}
.duo{display:grid;grid-template-columns:1fr 1fr;gap:22px;}
.mcard{border:1.5px solid var(--line);border-radius:20px;padding:24px;background:#fff;box-shadow:0 10px 30px rgba(1,14,50,.06);}
.mcard .tag{font-size:.78rem;font-weight:700;letter-spacing:.6px;text-transform:uppercase;color:var(--blue);margin-bottom:4px;}
.mcard .nm{font-size:1.15rem;font-weight:800;margin-bottom:16px;}
.verdict{display:flex;align-items:center;gap:12px;padding:16px 18px;border-radius:14px;}
.verdict.ok{background:var(--ok-bg);} .verdict.bad{background:var(--bad-bg);} .verdict.na{background:var(--soft);}
.verdict .ic{font-size:1.7rem;}
.verdict .t{font-weight:800;font-size:1.25rem;} .verdict.ok .t{color:var(--ok);} .verdict.bad .t{color:var(--bad);} .verdict.na .t{color:var(--muted);font-size:1rem;}
.verdict .s{font-size:.85rem;color:var(--muted);}
.prob-lbl{display:flex;justify-content:space-between;font-size:.85rem;color:var(--muted);margin:18px 0 6px;}
.prob-lbl b{color:var(--ink);font-size:1rem;}
.stFormSubmitButton > button, .stFormSubmitButton > button[kind="primaryFormSubmit"]{background:var(--blue) !important;color:#fff !important;border:none !important;
  border-radius:10px !important;font-weight:700 !important;padding:14px 20px !important;}
.stFormSubmitButton > button:hover{background:var(--blue-d) !important;}
.meter-wrap{position:relative;margin-top:26px;}
.meter-wrap .mark{position:absolute;top:-5px;height:22px;width:3px;background:var(--navy);border-radius:2px;}
.meter-wrap .mark span{position:absolute;top:-20px;left:50%;transform:translateX(-50%);font-size:.72rem;font-weight:700;color:var(--navy);white-space:nowrap;}
.win{display:inline-block;background:#fff4cc;color:#7a5b00;border:1px solid #f0d47a;border-radius:999px;padding:2px 10px;font-size:.75rem;font-weight:700;margin-left:8px;vertical-align:middle;}
.res-head{margin:30px 0 -14px;font-size:.92rem;color:var(--muted);} .res-head b{color:var(--ink);word-break:break-all;}
code, .stMarkdown code{background:#eef3ff !important;color:#152f75 !important;padding:1px 6px;border-radius:5px;font-size:.88em;}
.mnote{font-size:.83rem;color:var(--muted);margin-top:14px;line-height:1.55;}
.det{margin-top:22px;}
.det .res-grid{grid-template-columns:repeat(3,1fr);}
@media (max-width:900px){ .duo,.det .res-grid{grid-template-columns:1fr;} }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ==============================================================================
# 🤖 ESTADO DE LOS ARCHIVOS EXPORTADOS (proyecto3/models/)
# ==============================================================================
estado = estado_modelos()
NOMBRE_SVM = "SVM gaussiano (RBF)"
NOMBRE_RED = "Red neuronal Keras (32-16-1)"

motores = []
motores.append(("Red neuronal", estado["red"] and estado["scaler"]))
motores.append(("SVM RBF", estado["tradicional"]))
motor_txt = " · ".join(f"{n} {'✓' if ok else '(pendiente)'}" for n, ok in motores)

# ==============================================================================
# 🔝 BARRA DE ESTADO + ENCABEZADO FIJO
# ==============================================================================
on = lambda p: "on" if current_page == p else ""

md(f"""
<div class="pg-status">
  <span>Modelos: <b>{esc(motor_txt)}</b></span><span class="pg-dot"></span>
  <span>Dataset: <b>115.231 URLs únicas</b></span><span class="pg-dot"></span>
  <span>Privacidad: <b>evaluación volátil en memoria</b></span>
</div>
<header class="pg-header"><div class="pg-header-in">
  <a class="pg-logo" href="?page=analizar" target="_self">
    <div class="pg-logo-ico">🛡️</div>
    <span class="pg-logo-txt">PhishGuard</span>
  </a>
  <nav class="pg-nav">
    <a class="{on('analizar')}" href="?page=analizar" target="_self">Analizar URL</a>
    <a class="{on('modelos')}" href="?page=modelos" target="_self">Modelos y métricas</a>
    <a class="{on('ayuda')}" href="?page=ayuda" target="_self">Ayuda y consejos</a>
  </nav>
  <div class="pg-header-cta">
    <a class="pg-btn" href="?page=analizar" target="_self">Analizar URL</a>
  </div>
</div></header>
""")


# ==============================================================================
# Componentes de la comparación
# ==============================================================================


def _acc_red() -> str:
    """Accuracy de prueba de la red (de cada 100), leída de metricas.json, no escrita a mano."""
    try:
        return f"{float(leer_metricas()['red_neuronal']['accuracy']) * 100:.0f}"
    except Exception:
        return "—"

def tarjeta_veredicto(tag: str, nombre: str, clase: int | None, extra_html: str = "", nota: str = "") -> str:
    """Tarjeta de un modelo: badge verde (benigna) / rojo (phishing) / gris (no disponible)."""
    if clase is None:
        v = ('<div class="verdict na"><div class="ic">⏳</div><div>'
             '<div class="t">Modelo aún no exportado</div>'
             '<div class="s">Se activará solo cuando exista modelo_tradicional.joblib</div></div></div>')
    else:
        es_ph = clase == 1
        v = (f'<div class="verdict {"bad" if es_ph else "ok"}"><div class="ic">{"⚠️" if es_ph else "✅"}</div><div>'
             f'<div class="t">{"Peligrosa · Phishing" if es_ph else "Segura · Benigna"}</div>'
             f'<div class="s">{"Este enlace muestra señales de suplantación. No ingreses tus datos." if es_ph else "No se detectaron señales de phishing en este enlace."}</div></div></div>')
    nota_html = f'<div class="mnote">{nota}</div>' if nota else ""
    return (f'<div class="mcard"><div class="tag">{esc(tag)}</div><div class="nm">{esc(nombre)}</div>'
            f'{v}{extra_html}{nota_html}</div>')


def banner_consenso(coinciden: bool | None) -> str:
    if coinciden is None:
        return ('<div class="cons na"><div class="ic">ℹ️</div><div>Comparación pendiente'
                '<small>Falta el modelo tradicional exportado; por ahora solo se muestra la red neuronal.</small></div></div>')
    if coinciden:
        return ('<div class="cons ok"><div class="ic">✅</div><div>Ambos modelos coinciden en su diagnóstico'
                '<small>El SVM gaussiano y la red neuronal predicen la misma clase para esta URL.</small></div></div>')
    return ('<div class="cons warn"><div class="ic">⚠️</div><div>Discrepancia: la red neuronal y el SVM difieren en este enlace'
            '<small>Trátalo con precaución y verifica el sitio por un canal oficial.</small></div></div>')


# ==============================================================================
# 📄 PÁGINA 1: ANALIZAR URL (inferencia dual)
# ==============================================================================
if current_page == "analizar":
    EJ_PHISH = "https://bancopichincha-seguridad.webcindario.com/login.php?id=8823"

    if "url_input" not in st.session_state:
        st.session_state["url_input"] = ""

    def set_sample_url(target_url: str):
        # Un ejemplo rellena el campo y lanza el análisis de inmediato.
        st.session_state["url_input"] = target_url
        st.session_state["pendiente"] = True

    def pedir_analisis():
        st.session_state["pendiente"] = True

    md("""
    <div class="hero-h1">¿Es seguro este enlace? Analízalo antes de abrirlo</div>
    <div class="hero-lbl">Pega la URL que quieres revisar y presiona <b>Analizar URL</b>. La evalúan la red neuronal (modelo ganador) y el SVM gaussiano a la vez.</div>
    """)

    # ---------------- Formulario único ----------------
    with st.form("form_url", border=False):
        c_in, c_btn = st.columns([4, 1.3], gap="small")
        with c_in:
            st.text_input("URL a analizar", key="url_input",
                          placeholder="Ejemplo: https://www.mibanco.com/login",
                          label_visibility="collapsed")
        with c_btn:
            st.form_submit_button("🔍 Analizar URL", type="primary", width="stretch", on_click=pedir_analisis)

    md('<div class="try-lbl">¿No tienes una URL a mano? Prueba un ejemplo:</div>')
    examples = [
        ("🚨 Phishing banco", EJ_PHISH),
        ("🚨 Falso PayPal", "https://paypa1-verify-account.weebly.com/"),
        ("✅ Pichincha", "https://www.bancopichincha.com/"),
        ("✅ ESPE", "https://www.espe.edu.ec/"),
        ("⚖️ IP con login", "http://192.168.0.10/admin/login.php"),
    ]
    for col, (label, url) in zip(st.columns(len(examples)), examples):
        with col:
            st.button(label, key=f"ex_{label}", on_click=set_sample_url, args=(url,), width="stretch")

    # ---------------- Análisis (solo cuando el usuario lo pide) ----------------
    modelos_ok = estado["red"] and estado["scaler"]
    if not modelos_ok:
        st.error("Faltan archivos exportados en proyecto3/models/ (modelo_red.keras y/o scaler.joblib). "
                 "Ejecuten el notebook Proyecto3_Redes_Neuronales.ipynb para generarlos.")
    elif st.session_state.pop("pendiente", False):
        raw_url = (st.session_state.get("url_input") or "").strip()
        if not raw_url:
            st.warning("✍️ Escribe o pega una URL antes de presionar **Analizar URL**.")
        else:
            with st.status("🔎 Analizando la URL…", expanded=True) as estado_analisis:
                st.write(f"**1/3** Leyendo la dirección: {normalizar_url(raw_url)}")
                extract_features_from_url(raw_url)
                st.write("**2/3** Revisando sus características (longitud, símbolos, números, dominio…)")
                cargar_scaler(); cargar_red()
                if estado["tradicional"]:
                    cargar_tradicional()
                st.write("**3/3** Consultando a los dos modelos de inteligencia artificial…")
                r = predecir_dual(raw_url)
                estado_analisis.update(label="✅ Análisis completado", state="complete", expanded=False)
            st.toast("✅ Análisis completado", icon="🛡️")
            hora = datetime.now(timezone(timedelta(hours=-5))).strftime("%H:%M:%S")
            st.session_state["resultado"] = (r, hora)

    if modelos_ok and "resultado" not in st.session_state:
        md('<div class="res-empty" style="margin-top:28px">Aquí aparecerá el resultado cuando presiones <b>Analizar URL</b> o elijas un ejemplo.</div>')

    if modelos_ok and "resultado" in st.session_state:
        r, hora = st.session_state["resultado"]

        # Barra de la red: p = P(phishing) que entrega predict(), con la marca del umbral.
        # La nota muestra la probabilidad de la clase predicha: p si es phishing, 1 - p si es benigna.
        es_ph = r.clase_nn == 1
        color = "var(--bad)" if es_ph else "var(--ok)"
        p100, u100 = r.prob_clase_1 * 100, r.umbral * 100
        barra = (f'<div class="prob-lbl"><span>Nivel de riesgo de phishing</span>'
                 f'<b>{p100:.1f}%</b></div>'
                 f'<div class="meter-wrap"><div class="meter" style="margin:0"><div style="width:{p100:.1f}%;background:{color};"></div></div>'
                 f'<div class="mark" style="left:calc({u100:.1f}% - 1.5px)"><span>alerta desde {u100:.0f}%</span></div></div>')
        if es_ph:
            nota_red = (f"El riesgo ({p100:.1f}%) supera el límite de alerta ({u100:.0f}%), por eso el enlace se marca como peligroso. "
                        f"Probabilidad que la red da a este resultado: {r.probabilidad_mostrada*100:.1f}%.")
        else:
            nota_red = (f"El riesgo ({p100:.1f}%) está por debajo del límite de alerta ({u100:.0f}%), por eso el enlace se considera seguro. "
                        f"Probabilidad que la red da a este resultado: {r.probabilidad_mostrada*100:.1f}%.")
        nota_svm = "Este modelo da una segunda opinión: indica si el enlace es seguro o peligroso, sin calcular un porcentaje."

        md(f'<div class="res-head">Resultado para <b>{esc(r.url)}</b> · analizada a las {hora}</div>')
        md(banner_consenso(r.coinciden))
        md('<div class="duo">'
           + tarjeta_veredicto("Modelo principal · ganador", NOMBRE_RED, r.clase_nn, extra_html=barra, nota=nota_red)
           + tarjeta_veredicto("Modelo de referencia (RDA1)", NOMBRE_SVM, r.clase_svm, nota=nota_svm if r.clase_svm is not None else "")
           + '</div>')

        # Detalles legibles de la URL (no los usa el modelo; son de referencia)
        res = r.resumen
        kws = esc(", ".join(r.palabras_sensibles)) if r.palabras_sensibles else "Ninguna detectada"
        md(f"""
        <div class="res-card det">
          <div class="res-grid">
            <div><div class="f-lbl">Dominio / Host</div><div class="f-val">{esc(res['host']) or 'No especificado'}</div></div>
            <div><div class="f-lbl">Protocolo Web</div>
              <div class="f-val {'ok' if res['https'] else 'bad'}">{'HTTPS (cifrado)' if res['https'] else 'HTTP (inseguro)'}</div></div>
            <div><div class="f-lbl">Tipo de Dirección</div>
              <div class="f-val {'bad' if res['es_ip'] else ''}">{'Dirección IP directa' if res['es_ip'] else 'Nombre de dominio (DNS)'}</div></div>
            <div><div class="f-lbl">Longitud de URL</div><div class="f-val">{res['longitud']} caracteres</div></div>
            <div><div class="f-lbl">Caracteres especiales</div><div class="f-val">{res['especiales']}</div></div>
            <div><div class="f-lbl">Palabras sensibles (referencia)</div><div class="f-val">{kws}</div></div>
          </div>
        </div>
        """)

        with st.expander("Ver los datos de la URL que revisaron los modelos (22 características)"):
            st.dataframe([{"Variable": k, "Valor": round(float(v), 4)} for k, v in r.variables.items()],
                         width="stretch", hide_index=True)

    # ---------------- Contenido informativo ----------------
    md(f"""
    <div class="toc">
      <a href="#como" target="_self">¿Cómo funciona?</a>
      <a href="#que-no" target="_self">Limitaciones</a>
      <a href="#faq" target="_self">Preguntas frecuentes</a>
    </div>
    <div class="sec" id="como"><h2>¿Cómo funciona?</h2>
      <div class="steps">
        <div class="step"><div class="n">1</div><h4>Leemos la URL</h4><p>Tomamos solo el texto del enlace. No abrimos la página, así que analizarla es seguro.</p></div>
        <div class="step"><div class="n">2</div><h4>Buscamos señales</h4><p>Medimos 22 características: su longitud, cuántos números y símbolos tiene, si usa HTTPS, si es una dirección IP, entre otras.</p></div>
        <div class="step"><div class="n">3</div><h4>Dos modelos opinan</h4><p>La red neuronal (el modelo más preciso) calcula el nivel de riesgo, y el SVM da una segunda opinión. Si ambos coinciden, el resultado es más confiable.</p></div>
      </div></div>
    <div class="sec" id="que-no"><h2>¿Qué no puede revelar?</h2>
      <table class="tbl">
        <tr><td>El contenido de la página</td><td>Solo se analiza el texto del enlace: no se abre el sitio ni se revisan sus formularios.</td></tr>
        <tr><td>Enlaces largos de sitios reales</td><td>Un enlace legítimo muy largo, con números o parámetros, puede recibir más riesgo del real.</td></tr>
        <tr><td>Certeza absoluta</td><td>Es una estimación: si los modelos no coinciden o tienes dudas, entra al sitio escribiendo tú mismo la dirección oficial.</td></tr>
      </table></div>
    <div class="sec" id="faq"><h2>Preguntas frecuentes</h2>
      <details class="faq"><summary>¿Qué significa el nivel de riesgo?</summary><p>Es la probabilidad, de 0 % a 100 %, de que el enlace sea phishing según la red neuronal. Cuanto más alto, más sospechoso.</p></details>
      <details class="faq"><summary>¿Por qué la alerta empieza en 80 %?</summary><p>Probamos distintos límites y el 80 % fue el que mejor equilibra dos cosas: detectar los enlaces peligrosos y no alarmar con sitios que en realidad son seguros.</p></details>
      <details class="faq"><summary>¿Qué hago si los dos modelos no coinciden?</summary><p>Trata el enlace con precaución: no ingreses datos y verifica el sitio por un canal oficial.</p></details>
      <details class="faq"><summary>¿Qué tan confiable es?</summary><p>En pruebas con más de 23.000 enlaces que los modelos nunca habían visto, la red neuronal acertó en {_acc_red()} de cada 100. Puedes ver el detalle en <b>Modelos y métricas</b>.</p></details>
    </div>
    """)

# ==============================================================================
# 📄 PÁGINA 2: MODELOS Y MÉTRICAS
# ==============================================================================
elif current_page == "modelos":
    exp = {}
    ruta_exp = config.DIR_MODELOS / "experimento_keras.json"
    if ruta_exp.exists():
        exp = json.loads(ruta_exp.read_text(encoding="utf-8"))
    mejor_ep = exp.get("mejor_epoca", "—")

    md(f"""
    <div class="pg-title">Modelos y métricas</div>
    <div class="pg-sub">Así se comportaron los dos modelos con más de 23.000 enlaces de prueba que nunca habían visto durante su entrenamiento.</div>
    <div class="g2">
      <div class="card"><h3>Modelo de referencia · SVM gaussiano (RBF)</h3><ul>
        <li>Fue el mejor modelo del proyecto anterior (RDA1).</li>
        <li>Clasifica cada enlace como seguro o peligroso.</li>
        <li>Detecta muchos ataques, pero da más falsas alarmas con sitios legítimos.</li></ul></div>
      <div class="card"><h3>Modelo principal · Red neuronal Keras (32-16-1)</h3><ul>
        <li>Es el modelo ganador de este proyecto.</li>
        <li>Calcula un nivel de riesgo de 0 % a 100 % y da la alerta desde el {umbral_red()*100:.0f} %.</li>
        <li>Es el que más acierta en total y el que menos falsas alarmas genera.</li></ul></div>
    </div>
    """)

    # ---------------- Tabla de métricas (leída de metricas.json) ----------------
    metricas = leer_metricas()
    orden = [("svm_rbf", NOMBRE_SVM), ("red_neuronal", NOMBRE_RED)]
    claves = [c for c, _ in orden] + [c for c, v in metricas.items()
                                      if c not in dict(orden) and isinstance(v, dict)]
    filas = ""
    for clave in claves:
        m = metricas.get(clave)
        m = m if isinstance(m, dict) else None
        nombre = (m or {}).get("nombre") or dict(orden).get(clave, clave)
        nombres_usuario = {
            "svm_rbf": "SVM gaussiano (RBF) · modelo de referencia",
            "red_neuronal": f"Red neuronal (32-16-1) · alerta desde {float((m or {}).get('umbral', 0.8))*100:.0f} %",
            "red_neuronal_umbral_05": "Red neuronal (32-16-1) · versión inicial, alerta desde 50 %",
        }
        nombre = nombres_usuario.get(clave, nombre)
        if m:
            celdas = "".join(f"<td>{float(m[k])*100:.1f} %</td>" if k in m else "<td>—</td>"
                             for k in ("accuracy", "precision", "recall", "f1"))
        else:
            celdas = '<td colspan="4" style="color:var(--muted)">Pendiente: aún no está en metricas.json</td>'
        trofeo = '<span class="win">🏆 Ganador</span>' if (m or {}).get("ganador") else ""
        filas += f"<tr><td>{esc(nombre)}{trofeo}</td>{celdas}</tr>"

    fuente = ("Resultados calculados en el notebook del proyecto y leídos directamente de su archivo de métricas."
              if metricas else "⏳ Las métricas todavía no se han generado en el notebook del proyecto.")
    md(f"""
    <div class="sec"><h2>¿Qué tan bien funcionan?</h2>
      <p>{fuente}</p>
      <div style="overflow-x:auto"><table class="cmp">
        <tr><th>Modelo</th><th>Aciertos totales<br><small>(Accuracy)</small></th><th>Alertas correctas<br><small>(Precision)</small></th><th>Phishing detectado<br><small>(Recall)</small></th><th>Equilibrio general<br><small>(F1)</small></th></tr>
        {filas}
      </table></div>
      <table class="tbl" style="margin-top:18px">
        <tr><td>Aciertos totales</td><td>De cada 100 enlaces, cuántos clasificó bien (seguros y peligrosos).</td></tr>
        <tr><td>Alertas correctas</td><td>De cada 100 alertas de phishing, cuántas eran phishing de verdad. Más alto = menos falsas alarmas.</td></tr>
        <tr><td>Phishing detectado</td><td>De cada 100 enlaces de phishing reales, cuántos logró detectar.</td></tr>
        <tr><td>Equilibrio general</td><td>Combina las dos anteriores en un solo número. Es el criterio para elegir al ganador.</td></tr>
      </table></div>
    """)

    # ---------------- Arquitecturas probadas (experimento_keras.json) ----------------
    tabla = exp.get("tabla_comparativa", [])
    if tabla:
        cols = list(tabla[0].keys())
        cab = "".join(f"<th>{esc(c)}</th>" for c in cols)
        cuerpo = ""
        for fila in tabla:
            trofeo = " 🏆" if fila.get("Modelo") == exp.get("ganador") else ""
            cuerpo += "<tr>" + "".join(
                f"<td>{esc(fila[c])}{trofeo if c == 'Modelo' else ''}</td>" for c in cols) + "</tr>"
        md(f"""
        <div class="sec"><h2>Redes neuronales probadas</h2>
          <p>Para llegar a la red ganadora se probaron tres diseños distintos. Se eligió el que aprendía mejor sin memorizar los datos de entrenamiento.</p>
          <div style="overflow-x:auto"><table class="cmp"><tr>{cab}</tr>{cuerpo}</table></div></div>
        """)

    img = config.DIR_NOTEBOOKS / "curvas_perdida_modelos.png"
    if img.exists():
        md('<div class="sec"><h2>Cómo aprendieron las redes</h2>'
           '<p>Estas gráficas muestran cómo mejoró cada red durante su entrenamiento. La red ganadora (32-16-1) '
           f'alcanzó su mejor punto en la vuelta {mejor_ep}, y con la alerta en {umbral_red()*100:.0f} % llega al {_acc_red()} % de aciertos.</p></div>')
        st.image(str(img), width="stretch")

# ==============================================================================
# 📄 PÁGINA 3: AYUDA Y CONSEJOS
# ==============================================================================
else:
    md("""
    <div class="pg-title">Guía de ciberseguridad y consejos preventivos</div>
    <div class="pg-sub">Instrucciones recomendadas ante enlaces sospechosos y protocolo de mitigación ante filtración de datos.</div>
    <div class="g2">
      <div class="card alert"><h3>🚨 Si algún modelo clasifica una URL como phishing:</h3><ul>
        <li><strong>No accedas ni ingreses información:</strong> jamás digites contraseñas, cédulas, números de tarjeta ni códigos SMS/OTP.</li>
        <li><strong>Si los modelos discrepan, desconfía:</strong> una discrepancia indica que el enlace tiene rasgos ambiguos.</li>
        <li><strong>Usa el canal oficial:</strong> abre una nueva pestaña y escribe tú mismo la dirección oficial de tu banco o plataforma.</li>
        <li><strong>Reporta el intento de fraude</strong> a la institución suplantada o en tu cliente de correo.</li></ul></div>
      <div class="card"><h3>🔑 ¿Ingresaste credenciales o datos bancarios por error?</h3><ol>
        <li><strong>Cambia tu contraseña de inmediato</strong> desde el portal oficial.</li>
        <li><strong>Activa la autenticación en dos pasos (2FA/MFA).</strong></li>
        <li><strong>Comunícate con tu banco</strong> para bloquear tarjetas o transferencias.</li>
        <li><strong>Cierra las sesiones activas</strong> de tu cuenta en todos los dispositivos.</li></ol></div>
    </div>
    """)

# ==============================================================================
# 🔻 PIE DE PÁGINA
# ==============================================================================
md("""
<footer class="foot">
  <div class="foot-in">
    <div>
      <div class="brand">PhishGuard AI</div>
      <p>Detección de phishing en URLs: red neuronal (Keras) frente a SVM gaussiano. Proyecto 3 de Inteligencia Artificial, Semestre 6.</p>
    </div>
    <div>
      <h5>Autores del Proyecto</h5>
      <ul>
        <li>👨‍💻 Alejandro Flores</li>
        <li>👨‍💻 Paul Rosero</li>
        <li>👩‍💻 Gloria Chushig</li>
      </ul>
    </div>
    <div>
      <h5>Términos y privacidad</h5>
      <ul>
        <li><strong>Tratamiento de datos:</strong> las URLs se evalúan en memoria y no se almacenan.</li>
        <li><strong>Descargo de responsabilidad:</strong> prototipo académico; las clasificaciones son inferencias estadísticas y no sustituyen soluciones de seguridad empresariales.</li>
      </ul>
    </div>
  </div>
  <div class="foot-bottom">© 2026 PhishGuard AI · Proyecto académico.</div>
</footer>
""")
