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
    "cheese": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 2L2 7l1 13h18l1-13-10-5z"></path>'
        '<circle cx="8" cy="12" r="1.5" fill="{c}"></circle>'
        '<circle cx="15" cy="10" r="1" fill="{c}"></circle>'
        '<circle cx="14" cy="15" r="1.5" fill="{c}"></circle></svg>'
    ),
    "cat": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 5c-4 0-7 2.5-7 6 0 2 .9 3.8 2.3 4.9L6 19l3.5-1.5c.8.3 1.6.5 2.5.5s1.7-.2 2.5-.5L18 19l-1.3-3.1c1.4-1.1 2.3-2.9 2.3-4.9 0-3.5-3-6-7-6z"></path>'
        '<path d="M5 9L3 4l5 3"></path><path d="M19 9l2-5-5 3"></path>'
        '<circle cx="9" cy="11" r="1" fill="{c}"></circle><circle cx="15" cy="11" r="1" fill="{c}"></circle></svg>'
    ),
    "mouse": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<ellipse cx="12" cy="13" rx="6" ry="7"></ellipse>'
        '<circle cx="7" cy="6" r="3"></circle><circle cx="17" cy="6" r="3"></circle>'
        '<circle cx="10" cy="11" r="0.8" fill="{c}"></circle><circle cx="14" cy="11" r="0.8" fill="{c}"></circle>'
        '<path d="M12 15v4"></path></svg>'
    ),
    "trophy": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6"></path><path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18"></path>'
        '<path d="M4 22h16"></path><path d="M10 14.66V17c0 .55-.45 1-1 1H7v2h10v-2h-2c-.55 0-1-.45-1-1v-2.34"></path>'
        '<path d="M18 2H6v7a6 6 0 0 0 12 0V2z"></path></svg>'
    ),
    "skull": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="9" cy="12" r="1" fill="{c}"></circle><circle cx="15" cy="12" r="1" fill="{c}"></circle>'
        '<path d="M8 20v2h8v-2"></path><path d="M16 20a3 3 0 0 0 1.94-5.26 7 7 0 1 0-11.88 0A3 3 0 0 0 8 20h8z"></path></svg>'
    ),
    "swords": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="14.5 17.5 3 6 3 3 6 3 17.5 14.5"></polyline>'
        '<line x1="13" y1="19" x2="19" y2="13"></line><line x1="16" y1="16" x2="20" y2="20"></line>'
        '<polyline points="9.5 17.5 21 6 21 3 18 3 6.5 14.5"></polyline>'
        '<line x1="11" y1="19" x2="5" y2="13"></line><line x1="8" y1="16" x2="4" y2="20"></line></svg>'
    ),
    "flame": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3-1.072-2.143-.224-4.054 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0c0-1.153.433-2.294 1-3a2.5 2.5 0 0 0 2.5 2.5z"></path></svg>'
    ),
    "radar": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"></circle><circle cx="12" cy="12" r="6"></circle><circle cx="12" cy="12" r="2"></circle>'
        '<line x1="12" y1="2" x2="12" y2="22"></line><line x1="2" y1="12" x2="22" y2="12"></line></svg>'
    ),
    "portal": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" '
        'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<ellipse cx="12" cy="12" rx="10" ry="5" transform="rotate(-30 12 12)"></ellipse>'
        '<circle cx="12" cy="12" r="2" fill="{c}"></circle></svg>'
    ),
}


def get_icon(name: str, size: int = 16, color: str = "currentColor") -> str:
    """Devuelve la cadena HTML SVG del icono vectorial solicitado."""
    template = ICONOS_SVG.get(name, ICONOS_SVG["info"])
    return template.format(s=size, c=color)


# ==============================================================================
# INYECCIÓN DE ESTILOS CSS TEMÁTICOS ("NIGHT STREET CHASE: GATO VS RATÓN")
# ==============================================================================

CSS_DASHBOARD = """
<style>
/* 1. Tipografía y Estructura Global con Atmósfera Urbana Nocturna */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

code, pre {
    font-family: 'JetBrains Mono', Consolas, monospace !important;
}

/* Fondo sutil con destello de asfalto nocturno */
.stApp {
    background: radial-gradient(circle at 50% 0%, #111827 0%, #0B0F19 60%, #070A10 100%) !important;
}

/* 2. Barra Lateral y Branding Temático */
[data-testid="stSidebar"] {
    background-color: #0A0E17 !important;
    border-right: 1px solid rgba(245, 158, 11, 0.15) !important;
}

.brand-card {
    padding: 18px 16px;
    background: linear-gradient(135deg, rgba(245, 158, 11, 0.12) 0%, rgba(15, 23, 42, 0.85) 60%, rgba(239, 68, 68, 0.10) 100%);
    border: 1px solid rgba(245, 158, 11, 0.25);
    border-radius: 12px;
    margin-bottom: 20px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4), inset 0 1px 0 rgba(255, 255, 255, 0.05);
    position: relative;
    overflow: hidden;
}

.brand-card::after {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, #F59E0B, #EF4444, #38BDF8);
}

.brand-title {
    font-size: 1.12rem;
    font-weight: 800;
    letter-spacing: 0.05em;
    display: flex;
    align-items: center;
    gap: 10px;
    background: linear-gradient(90deg, #F59E0B 0%, #FBBF24 50%, #38BDF8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.brand-subtitle {
    font-size: 0.72rem;
    color: #94A3B8;
    margin-top: 6px;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-weight: 600;
    display: flex;
    align-items: center;
    gap: 6px;
}

.radar-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.3);
    color: #34D399;
    padding: 4px 8px;
    border-radius: 20px;
    font-size: 0.70rem;
    font-weight: 600;
    margin-top: 10px;
}

/* 3. Pestañas (Tabs) Estilizadas con Brillo Táctico */
.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    border-bottom: 1px solid #1E293B;
    padding-bottom: 8px;
}

.stTabs [data-baseweb="tab"] {
    height: 42px;
    padding: 0 18px;
    border-radius: 8px;
    background-color: rgba(15, 23, 42, 0.5);
    color: #94A3B8 !important;
    font-weight: 600;
    font-size: 0.88rem;
    border: 1px solid #1E293B;
    transition: all 0.2s ease-in-out;
}

.stTabs [data-baseweb="tab"]:hover {
    color: #F8FAFC !important;
    background-color: rgba(30, 41, 59, 0.8);
    border-color: #334155;
    transform: translateY(-1px);
}

.stTabs [aria-selected="true"] {
    color: #FBBF24 !important;
    background: linear-gradient(180deg, rgba(245, 158, 11, 0.15) 0%, rgba(15, 23, 42, 0.9) 100%) !important;
    border-color: rgba(245, 158, 11, 0.4) !important;
    border-bottom: 2px solid #F59E0B !important;
    font-weight: 700;
    box-shadow: 0 4px 12px rgba(245, 158, 11, 0.15);
}

/* 4. Tarjetas de Métricas HUD Táctico */
.metric-card {
    background: rgba(17, 24, 39, 0.85);
    backdrop-filter: blur(10px);
    border: 1px solid #1F2937;
    border-radius: 12px;
    padding: 16px;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    position: relative;
    overflow: hidden;
}

.metric-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.5);
}

.metric-card-cheese {
    border-left: 4px solid #F59E0B;
    box-shadow: 0 4px 16px rgba(245, 158, 11, 0.12);
}

.metric-card-danger {
    border-left: 4px solid #EF4444;
    box-shadow: 0 4px 16px rgba(239, 68, 68, 0.15);
}

.metric-card-optimo {
    border-left: 4px solid #10B981;
    box-shadow: 0 4px 16px rgba(16, 185, 129, 0.15);
}

.metric-card-tunnel {
    border-left: 4px solid #8B5CF6;
    box-shadow: 0 4px 16px rgba(139, 92, 246, 0.15);
}

.metric-card-default {
    border-left: 4px solid #38BDF8;
    box-shadow: 0 4px 16px rgba(56, 189, 248, 0.12);
}

.metric-label {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94A3B8;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 8px;
}

.metric-value {
    font-size: 1.55rem;
    font-weight: 800;
    color: #F8FAFC;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
}

.metric-sub {
    font-size: 0.75rem;
    color: #64748B;
    margin-top: 6px;
    font-weight: 500;
}

/* 5. Tarjetas de Notificación Metodológica */
.methodology-notice {
    background: linear-gradient(90deg, rgba(14, 19, 31, 0.95) 0%, rgba(15, 23, 42, 0.9) 100%);
    border: 1px solid #1E293B;
    border-left: 4px solid #38BDF8;
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 20px;
    display: flex;
    align-items: flex-start;
    gap: 12px;
    font-size: 0.85rem;
    color: #CBD5E1;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25);
}

.methodology-notice-title {
    font-weight: 700;
    color: #F8FAFC;
    margin-bottom: 2px;
}

/* 6. Estados de Partida Interactiva (Victoria y Derrota) */
@keyframes pulse-green {
    0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.5); }
    70% { box-shadow: 0 0 0 12px rgba(16, 185, 129, 0); }
    100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
}

@keyframes pulse-red {
    0% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.5); }
    70% { box-shadow: 0 0 0 12px rgba(239, 68, 68, 0); }
    100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
}

.status-badge {
    padding: 12px 18px;
    border-radius: 10px;
    font-size: 0.92rem;
    font-weight: 600;
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 16px;
}

.status-victory {
    background: linear-gradient(90deg, rgba(16, 185, 129, 0.2) 0%, rgba(16, 185, 129, 0.08) 100%);
    border: 1px solid #10B981;
    color: #34D399;
    animation: pulse-green 2s infinite;
}

.status-defeat {
    background: linear-gradient(90deg, rgba(239, 68, 68, 0.25) 0%, rgba(239, 68, 68, 0.08) 100%);
    border: 1px solid #EF4444;
    color: #F87171;
    animation: pulse-red 2s infinite;
}

.status-truncated {
    background-color: rgba(245, 158, 11, 0.15);
    border: 1px solid #F59E0B;
    color: #FBBF24;
}

/* 7. Botones de Control Tactiles tipo Arcade */
.stButton > button {
    border-radius: 8px !important;
    border: 1px solid #334155 !important;
    background: linear-gradient(180deg, #1E293B 0%, #0F172A 100%) !important;
    color: #F8FAFC !important;
    font-weight: 600 !important;
    padding: 8px 16px !important;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.3) !important;
    transition: all 0.18s ease-in-out !important;
}

.stButton > button:hover {
    border-color: #F59E0B !important;
    background: linear-gradient(180deg, #27354A 0%, #162033 100%) !important;
    color: #FBBF24 !important;
    transform: translateY(-2px);
    box-shadow: 0 4px 14px rgba(245, 158, 11, 0.25) !important;
}

.stButton > button:active {
    transform: translateY(0);
}

/* 8. Insignias de Algoritmos Personalizadas */
.algo-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 6px;
    font-size: 0.78rem;
    font-weight: 700;
}
.algo-pill-ql { background: rgba(245, 158, 11, 0.18); border: 1px solid #F59E0B; color: #FBBF24; }
.algo-pill-sarsa { background: rgba(56, 189, 248, 0.18); border: 1px solid #38BDF8; color: #7DD3FC; }
.algo-pill-mc { background: rgba(168, 85, 247, 0.18); border: 1px solid #A855F7; color: #C084FC; }
.algo-pill-dp { background: rgba(16, 185, 129, 0.18); border: 1px solid #10B981; color: #6EE7B7; }
.algo-pill-td0 { background: rgba(148, 163, 184, 0.18); border: 1px solid #94A3B8; color: #CBD5E1; }
</style>
"""


def inyectar_estilos_profesionales():
    """Inyecta el sistema de diseño CSS temático en la aplicación Streamlit."""
    st.markdown(CSS_DASHBOARD, unsafe_allow_html=True)


def banner_metodologico(texto: str, titulo: str = "Aviso Metodológico"):
    """Renderiza un banner metodológico formal con icono vectorial."""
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


def tarjeta_metrica(
    label: str,
    valor: str,
    icono_nombre: Optional[str] = None,
    subtexto: Optional[str] = None,
    variante: str = "default",
):
    """
    Renderiza una tarjeta de KPI HUD con estilo temático y resplandor personalizado.
    variantes permitidas: 'cheese', 'danger', 'optimo', 'tunnel', 'default'.
    """
    colores_icono = {
        "cheese": "#F59E0B",
        "danger": "#EF4444",
        "optimo": "#10B981",
        "tunnel": "#8B5CF6",
        "default": "#38BDF8",
    }
    color_ico = colores_icono.get(variante, "#94A3B8")
    icono_html = f"<span>{get_icon(icono_nombre, size=15, color=color_ico)}</span>" if icono_nombre else ""
    sub_html = f'<div class="metric-sub">{subtexto}</div>' if subtexto else ""
    clase_variante = f"metric-card metric-card-{variante}"

    html = f"""
    <div class="{clase_variante}">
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
    "qlearning": "#F59E0B",   # Ámbar Dorado (El más rápido hacia el queso)
    "sarsa": "#38BDF8",       # Azul Zafiro (El evasor seguro)
    "montecarlo": "#A855F7",  # Púrpura (El analista episódico)
    "td0": "#06B6D4",         # Cyan (El predictor pasivo)
    "dp": "#10B981",          # Verde Esmeralda (Bellman Ground Truth Óptimo)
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
