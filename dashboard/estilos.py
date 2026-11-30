"""
Módulo de Estilos y Componentes Visuales Profesionales para el Dashboard.
Proporciona:
1. Biblioteca de iconos vectoriales SVG limpios (estándar Lucide / Feather), eliminando emojis.
2. Inyección de CSS corporativo/académico ("Deep Slate & Precision Blue").
3. Plantilla y estetización uniforme para gráficos Plotly.
4. Componentes visuales HTML/CSS para badges, avisos metodológicos y tarjetas de métricas.

Separación estricta de responsabilidades:
- Este módulo NO importa el entorno de simulación, agentes ni scripts de entrenamiento.
"""

from typing import Optional
import streamlit as st


# ==============================================================================
# BIBLIOTECA DE ICONOS VECTORIALES SVG (LUCIDE / FEATHER CLEAN SPEC)
# ==============================================================================

ICONOS_SVG = {
    "activity": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline></svg>'
    ),
    "trending-up": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="23 6 13.5 15.5 8.5 10.5 1 18"></polyline>'
        '<polyline points="17 6 23 6 23 12"></polyline></svg>'
    ),
    "layers": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polygon points="12 2 2 7 12 12 22 7 12 2"></polygon>'
        '<polyline points="2 17 12 22 22 17"></polyline>'
        '<polyline points="2 12 12 17 22 12"></polyline></svg>'
    ),
    "grid": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="3" y="3" width="7" height="7"></rect><rect x="14" y="3" width="7" height="7"></rect>'
        '<rect x="14" y="14" width="7" height="7"></rect><rect x="3" y="14" width="7" height="7"></rect></svg>'
    ),
    "bar-chart": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="18" y1="20" x2="18" y2="10"></line><line x1="12" y1="20" x2="12" y2="4"></line>'
        '<line x1="6" y1="20" x2="6" y2="14"></line></svg>'
    ),
    "refresh-cw": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="23 4 23 10 17 10"></polyline><polyline points="1 20 1 14 7 14"></polyline>'
        '<path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"></path></svg>'
    ),
    "box": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"></path>'
        '<polyline points="3.27 6.96 12 12.01 20.73 6.96"></polyline><line x1="12" y1="22.08" x2="12" y2="12"></line></svg>'
    ),
    "terminal": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="4 17 10 11 4 5"></polyline><line x1="12" y1="19" x2="20" y2="19"></line></svg>'
    ),
    "shield": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path></svg>'
    ),
    "info": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"></circle><line x1="12" y1="16" x2="12" y2="12"></line>'
        '<line x1="12" y1="8" x2="12.01" y2="8"></line></svg>'
    ),
    "check-circle": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline></svg>'
    ),
    "x-circle": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"></circle><line x1="15" y1="9" x2="9" y2="15"></line>'
        '<line x1="9" y1="9" x2="15" y2="15"></line></svg>'
    ),
    "alert-triangle": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path>'
        '<line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>'
    ),
    "sliders": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="4" y1="21" x2="4" y2="14"></line><line x1="4" y1="10" x2="4" y2="3"></line>'
        '<line x1="12" y1="21" x2="12" y2="12"></line><line x1="12" y1="8" x2="12" y2="3"></line>'
        '<line x1="20" y1="21" x2="20" y2="16"></line><line x1="20" y1="12" x2="20" y2="3"></line>'
        '<line x1="1" y1="14" x2="7" y2="14"></line><line x1="9" y1="8" x2="15" y2="8"></line>'
        '<line x1="17" y1="16" x2="23" y2="16"></line></svg>'
    ),
    "cpu": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="4" y="4" width="16" height="16" rx="2" ry="2"></rect><rect x="9" y="9" width="6" height="6"></rect>'
        '<line x1="9" y1="1" x2="9" y2="4"></line><line x1="15" y1="1" x2="15" y2="4"></line>'
        '<line x1="9" y1="20" x2="9" y2="23"></line><line x1="15" y1="20" x2="15" y2="23"></line>'
        '<line x1="20" y1="9" x2="23" y2="9"></line><line x1="20" y1="14" x2="23" y2="14"></line>'
        '<line x1="1" y1="9" x2="4" y2="9"></line><line x1="1" y1="14" x2="4" y2="14"></line></svg>'
    ),
    "target": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"></circle><circle cx="12" cy="12" r="6"></circle>'
        '<circle cx="12" cy="12" r="2"></circle></svg>'
    ),
    "zap": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon></svg>'
    ),
    "compass": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"></circle><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"></polygon></svg>'
    ),
}


def get_icon(name: str, size: int = 16, color: str = "currentColor") -> str:
    """Devuelve la cadena HTML SVG del icono vectorial solicitado."""
    template = ICONOS_SVG.get(name, ICONOS_SVG["info"])
    return template.format(s=size, c=color)


# ==============================================================================
# INYECCIÓN DE ESTILOS CSS PROFESIONALES ("DEEP SLATE & PRECISION BLUE")
# ==============================================================================

CSS_DASHBOARD = """
<style>
/* 1. Tipografía y Estructura Global */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

code, pre {
    font-family: 'JetBrains Mono', Consolas, monospace !important;
}

/* 2. Barra Lateral y Branding */
[data-testid="stSidebar"] {
    background-color: #0E131F !important;
    border-right: 1px solid #1E293B !important;
}

.brand-card {
    padding: 16px;
    background: linear-gradient(180deg, #131B2E 0%, #0E131F 100%);
    border: 1px solid #1E293B;
    border-radius: 8px;
    margin-bottom: 20px;
}
.brand-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: 0.04em;
    display: flex;
    align-items: center;
    gap: 8px;
}
.brand-subtitle {
    font-size: 0.75rem;
    color: #94A3B8;
    margin-top: 4px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

/* 3. Pestañas (Tabs) Estilizadas */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid #1E293B;
    padding-bottom: 4px;
}

.stTabs [data-baseweb="tab"] {
    height: 40px;
    padding: 0 16px;
    border-radius: 6px;
    background-color: transparent;
    color: #94A3B8 !important;
    font-weight: 500;
    font-size: 0.88rem;
    border: 1px solid transparent;
    transition: all 0.15s ease-in-out;
}

.stTabs [data-baseweb="tab"]:hover {
    color: #F8FAFC !important;
    background-color: #111827;
}

.stTabs [aria-selected="true"] {
    color: #38BDF8 !important;
    background-color: #0F172A !important;
    border-color: #1E293B !important;
    border-bottom: 2px solid #38BDF8 !important;
    font-weight: 600;
}

/* 4. Tarjetas de Métricas Ejecutivas */
.metric-card {
    background-color: #111827;
    border: 1px solid #1F2937;
    border-radius: 8px;
    padding: 14px 16px;
    box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.3);
}
.metric-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
    margin-bottom: 6px;
    display: flex;
    align-items: center;
    gap: 6px;
}
.metric-value {
    font-size: 1.45rem;
    font-weight: 700;
    color: #F8FAFC;
    font-variant-numeric: tabular-nums;
}
.metric-sub {
    font-size: 0.75rem;
    color: #64748B;
    margin-top: 4px;
}

/* 5. Tarjetas de Notificación Metodológica */
.methodology-notice {
    background: #0B132B;
    border: 1px solid #1D2D50;
    border-left: 4px solid #38BDF8;
    border-radius: 6px;
    padding: 10px 14px;
    margin-bottom: 16px;
    display: flex;
    align-items: flex-start;
    gap: 10px;
    font-size: 0.85rem;
    color: #CBD5E1;
}
.methodology-notice-title {
    font-weight: 600;
    color: #F8FAFC;
}

/* 6. Estados de Partida (Jugar tú) */
.status-badge {
    padding: 10px 14px;
    border-radius: 6px;
    font-size: 0.88rem;
    font-weight: 500;
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 14px;
}
.status-victory {
    background-color: rgba(16, 185, 129, 0.12);
    border: 1px solid #059669;
    color: #34D399;
}
.status-defeat {
    background-color: rgba(239, 68, 68, 0.12);
    border: 1px solid #DC2626;
    color: #F87171;
}
.status-truncated {
    background-color: rgba(245, 158, 11, 0.12);
    border: 1px solid #D97706;
    color: #FBBF24;
}

/* 7. Botones de Control */
.stButton > button {
    border-radius: 6px !important;
    border: 1px solid #334155 !important;
    background-color: #1E293B !important;
    color: #F8FAFC !important;
    font-weight: 500 !important;
    transition: all 0.15s ease-in-out !important;
}

.stButton > button:hover {
    border-color: #38BDF8 !important;
    background-color: #0F172A !important;
    color: #38BDF8 !important;
    transform: translateY(-1px);
}

.stButton > button:active {
    transform: translateY(0);
}

/* 8. Insignias de Algoritmos */
.algo-pill {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: 600;
}
.algo-pill-ql { background: rgba(59, 130, 246, 0.15); border: 1px solid #3B82F6; color: #60A5FA; }
.algo-pill-sarsa { background: rgba(16, 185, 129, 0.15); border: 1px solid #10B981; color: #34D399; }
.algo-pill-mc { background: rgba(245, 158, 11, 0.15); border: 1px solid #F59E0B; color: #FBBF24; }
.algo-pill-dp { background: rgba(139, 92, 246, 0.15); border: 1px solid #8B5CF6; color: #A78BFA; }
</style>
"""


def inyectar_estilos_profesionales():
    """Inyecta el sistema de diseño CSS corporativo en la aplicación Streamlit."""
    st.markdown(CSS_DASHBOARD, unsafe_allow_html=True)


def banner_metodologico(texto: str, titulo: str = "Aviso Metodológico"):
    """Renderiza un banner metodológico formal sin emojis."""
    icono_shield = get_icon("shield", size=18, color="#38BDF8")
    html = f"""
    <div class="methodology-notice">
        <div>{icono_shield}</div>
        <div>
            <div class="methodology-notice-title">{titulo}</div>
            <div>{texto}</div>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def tarjeta_metrica(label: str, valor: str, icono_nombre: Optional[str] = None, subtexto: Optional[str] = None):
    """Renderiza una tarjeta de KPI analítica con formato tipográfico profesional."""
    icono_html = f"<span>{get_icon(icono_nombre, size=14, color='#94A3B8')}</span>" if icono_nombre else ""
    sub_html = f'<div class="metric-sub">{subtexto}</div>' if subtexto else ""
    html = f"""
    <div class="metric-card">
        <div class="metric-label">{icono_html} {label}</div>
        <div class="metric-value">{valor}</div>
        {sub_html}
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


# ==============================================================================
# ESTETIZACIÓN UNIFORME DE GRÁFICOS PLOTLY
# ==============================================================================

PALETA_ALGORITMOS = {
    "qlearning": "#3B82F6",  # Azul Zafiro
    "sarsa": "#10B981",      # Verde Esmeralda
    "montecarlo": "#F59E0B", # Ámbar Dorado
    "td0": "#06B6D4",        # Cyan
    "dp": "#8B5CF6",         # Púrpura Bellman Óptimo
}


def aplicar_tema_plotly(fig, height: Optional[int] = None):
    """
    Aplica una plantilla oscura de alta precisión a cualquier gráfico Plotly.
    Fondo transparente integrado con el canvas, tipografía Inter y cuadrícula sutil.
    """
    layout_update = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font=dict(family="Inter, -apple-system, sans-serif", color="#CBD5E1", size=12),
        margin=dict(l=45, r=25, t=45, b=40),
        xaxis=dict(
            gridcolor="#1E293B",
            zerolinecolor="#334155",
            showgrid=True,
            linecolor="#334155",
            tickfont=dict(color="#94A3B8"),
        ),
        yaxis=dict(
            gridcolor="#1E293B",
            zerolinecolor="#334155",
            showgrid=True,
            linecolor="#334155",
            tickfont=dict(color="#94A3B8"),
        ),
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.65)",
            bordercolor="#1E293B",
            borderwidth=1,
            font=dict(color="#F8FAFC", size=11),
        ),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#38BDF8",
            font=dict(family="Inter, sans-serif", color="#F8FAFC", size=12),
        ),
    )
    if height:
        layout_update["height"] = height
    fig.update_layout(**layout_update)
    return fig
