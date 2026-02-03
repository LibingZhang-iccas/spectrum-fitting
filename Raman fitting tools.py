import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score
import plotly.graph_objects as go

# ==========================================
# 0. Global Page Configuration
# ==========================================
st.set_page_config(page_title="Raman Spectrum Fitting Tool", layout="wide")

# ==========================================
# Global Plot Config: SVG Export
# ==========================================
config_svg = {
    'toImageButtonOptions': {
        'format': 'svg',
        'filename': 'fitted_spectrum',
        'height': 600,
        'width': 800,
        'scale': 1
    },
    'displaylogo': False
}


# ==========================================
# Helper Function: Publication Ready Style
# ==========================================
def make_publication_ready(fig, height=500):
    fig.update_layout(
        template="simple_white",
        height=height,
        font=dict(family="Arial", size=14, color="black"),
        title=dict(font=dict(family="Arial", size=18, color="black")),
        margin=dict(l=60, r=20, t=50, b=50),
        xaxis=dict(
            showline=True, linewidth=1, linecolor='black',
            mirror=True, ticks='inside', tickwidth=1, tickcolor='black', ticklen=6,
            showgrid=False,
            title_font=dict(family="Arial", size=16, color="black"),
            tickfont=dict(family="Arial", size=14, color="black")
        ),
        yaxis=dict(
            showline=True, linewidth=1, linecolor='black',
            mirror=True, ticks='inside', tickwidth=1, tickcolor='black', ticklen=6,
            showgrid=False, zeroline=False,
            title_font=dict(family="Arial", size=16, color="black"),
            tickfont=dict(family="Arial", size=14, color="black")
        ),
        legend=dict(
            bgcolor='rgba(255,255,255,0.8)',
            bordercolor='black',
            borderwidth=0.5,
            font=dict(family="Arial", size=12, color="black")
        )
    )
    return fig


# ==========================================
# 1. Math Models
# ==========================================

def lorentzian_function(x, area, center, width):
    return (2 * area * width / np.pi) / (4 * (x - center) ** 2 + width ** 2)


def two_lorentzian(x, a1, c1, w1, a2, c2, w2):
    return lorentzian_function(x, a1, c1, w1) + lorentzian_function(x, a2, c2, w2)


def three_lorentzian(x, a1, c1, w1, a2, c2, w2, a3, c3, w3):
    return lorentzian_function(x, a1, c1, w1) + lorentzian_function(x, a2, c2, w2) + lorentzian_function(x, a3, c3, w3)


# ==========================================
# 2. Fitting Engines
# ==========================================

def preprocess_data(x_data, y_data, range_min, range_max):
    mask = (x_data >= range_min) & (x_data <= range_max)
    x_roi = x_data[mask]
    y_roi = y_data[mask]

    if len(x_roi) < 10:
        return None, None, None, "Insufficient data"

    try:
        y_start = np.mean(y_roi[:3])
        y_end = np.mean(y_roi[-3:])
        x_start = np.mean(x_roi[:3])
        x_end = np.mean(x_roi[-3:])
        slope = (y_end - y_start) / (x_end - x_start)
        intercept = y_start - slope * x_start
        baseline = slope * x_roi + intercept
        y_roi_corrected = y_roi - baseline
    except:
        y_roi_corrected = y_roi
        baseline = np.zeros_like(y_roi)

    y_roi_corrected = np.maximum(y_roi_corrected, 0)
    return x_roi, y_roi_corrected, baseline, None


def fit_two_peaks(x_roi, y_corr, baseline):
    """Targets ~2040 and ~2080 cm-1"""
    try:
        max_h = np.max(y_corr)
        init_area = max_h * 5.0

        # Guesses: [Area1, 2040, 10, Area2, 2080, 10]
        p0 = [init_area, 2040, 10.0, init_area, 2080, 10.0]

        # Bounds: Centers restricted to 2020-2060 and 2060-2100
        bounds_lower = [0, 2020, 1.0, 0, 2060, 1.0]
        bounds_upper = [np.inf, 2060, 100.0, np.inf, 2100, 100.0]

        popt, _ = curve_fit(two_lorentzian, x_roi, y_corr, p0=p0, bounds=(bounds_lower, bounds_upper), maxfev=10000)

        y_fit = two_lorentzian(x_roi, *popt)
        r2 = r2_score(y_corr, y_fit)

        return {
            "Model": "2-Peak",
            "Total_Area": popt[0] + popt[3],
            "Area_1": popt[0], "Center_1": popt[1], "Width_1": popt[2],
            "Area_2": popt[3], "Center_2": popt[4], "Width_2": popt[5],
            "R2": r2,
            "x_roi": x_roi, "y_corr": y_corr, "y_fit": y_fit, "baseline": baseline,
            "y_p1": lorentzian_function(x_roi, popt[0], popt[1], popt[2]),
            "y_p2": lorentzian_function(x_roi, popt[3], popt[4], popt[5])
        }
    except:
        return None


def fit_three_peaks(x_roi, y_corr, baseline):
    """Targets ~2030, ~2060, ~2090 cm-1"""
    try:
        max_h = np.max(y_corr)
        init_area = max_h * 5.0

        # Guesses: [Area, 2030, 10, Area, 2060, 10, Area, 2090, 10]
        p0 = [init_area, 2030, 10.0, init_area, 2060, 10.0, init_area, 2090, 10.0]

        # Bounds
        bounds_lower = [0, 2015, 1.0, 0, 2045, 1.0, 0, 2075, 1.0]
        bounds_upper = [np.inf, 2045, 100.0, np.inf, 2075, 100.0, np.inf, 2105, 100.0]

        popt, _ = curve_fit(three_lorentzian, x_roi, y_corr, p0=p0, bounds=(bounds_lower, bounds_upper), maxfev=10000)

        y_fit = three_lorentzian(x_roi, *popt)
        r2 = r2_score(y_corr, y_fit)

        return {
            "Model": "3-Peak",
            "Total_Area": popt[0] + popt[3] + popt[6],
            "Area_1": popt[0], "Center_1": popt[1], "Width_1": popt[2],
            "Area_2": popt[3], "Center_2": popt[4], "Width_2": popt[5],
            "Area_3": popt[6], "Center_3": popt[7], "Width_3": popt[8],
            "R2": r2,
            "x_roi": x_roi, "y_corr": y_corr, "y_fit": y_fit, "baseline": baseline,
            "y_p1": lorentzian_function(x_roi, popt[0], popt[1], popt[2]),
            "y_p2": lorentzian_function(x_roi, popt[3], popt[4], popt[5]),
            "y_p3": lorentzian_function(x_roi, popt[6], popt[7], popt[8])
        }
    except:
        return None


# ==========================================
# 3. Main Application
# ==========================================

st.title("📊 Raman Spectrum Fitting")


# --- Sidebar ---
st.sidebar.header("1. Data Input")
uploaded_file = st.sidebar.file_uploader("Upload Data (CSV/Excel)", type=["csv", "xlsx"])

st.sidebar.divider()
st.sidebar.header("2. Parameters")
fit_min = st.sidebar.number_input("Lower Bound (cm⁻¹)", 1800.0, 2020.0, 1900.0)
fit_max = st.sidebar.number_input("Upper Bound (cm⁻¹)", 2100.0, 2400.0, 2250.0)

# Session State Initialization
if 'fit_done' not in st.session_state:
    st.session_state['fit_done'] = False
    st.session_state['res_2peak'] = None
    st.session_state['res_3peak'] = None
    st.session_state['best_model'] = "3-Peak"

# --- Logic: Load & Fit ---
if uploaded_file:
    # Button to Trigger Fitting
    if st.sidebar.button("Run Smart Fitting", type="primary"):
        with st.spinner("Analyzing spectral features..."):
            try:
                # Load Data
                if uploaded_file.name.endswith('.csv'):
                    df_raw = pd.read_csv(uploaded_file)
                else:
                    df_raw = pd.read_excel(uploaded_file)

                wavenumbers = pd.to_numeric(df_raw.iloc[:, 0], errors='coerce').values
                intensity = pd.to_numeric(df_raw.iloc[:, 1], errors='coerce').values
                valid_mask = ~np.isnan(wavenumbers) & ~np.isnan(intensity)
                x_data, y_data = wavenumbers[valid_mask], intensity[valid_mask]

                # Preprocess
                x_roi, y_corr, baseline, err = preprocess_data(x_data, y_data, fit_min, fit_max)

                if err:
                    st.error(err)
                else:
                    # Run BOTH algorithms
                    res2 = fit_two_peaks(x_roi, y_corr, baseline)
                    res3 = fit_three_peaks(x_roi, y_corr, baseline)

                    st.session_state['res_2peak'] = res2
                    st.session_state['res_3peak'] = res3

                    # Logic to determine best fit
                    r2_2 = res2['R2'] if res2 else -1
                    r2_3 = res3['R2'] if res3 else -1

                    if r2_2 > r2_3:
                        st.session_state['best_model'] = "2-Peak"
                    else:
                        st.session_state['best_model'] = "3-Peak"

                    st.session_state['fit_done'] = True

            except Exception as e:
                st.error(f"Error: {e}")

# --- Display Logic ---
if st.session_state['fit_done']:
    res2 = st.session_state['res_2peak']
    res3 = st.session_state['res_3peak']

    st.sidebar.divider()
    st.sidebar.header("3. Model Selection")

    # Selection Logic
    best_mode = st.session_state['best_model']

    # Sidebar Radio to Override
    view_mode = st.sidebar.radio(
        "Select Model to View:",
        options=["Auto (Best Fit)", "2-Peak Model", "3-Peak Model"],
        index=0
    )

    # Determine which dictionary to use based on Sidebar
    active_res = None
    if "Auto" in view_mode:
        active_res = res2 if best_mode == "2-Peak" else res3
    elif "2-Peak" in view_mode:
        active_res = res2
    else:
        active_res = res3

    if active_res is None:
        st.warning("The selected model failed to converge. Please switch to the other model.")
    else:
        # Layout
        st.divider()
        st.subheader(f"Results: {active_res['Model']} Model")

        col_plot, col_metrics = st.columns([3, 1])

        with col_plot:
            fig = go.Figure()
            x_plot = active_res['x_roi']

            # 1. Raw Data
            fig.add_trace(go.Scatter(
                x=x_plot, y=active_res['y_corr'], mode='markers', name='Raw Data (B.C.)',
                marker=dict(color='gray', opacity=0.5, size=6)
            ))

            # 2. Total Fit
            fig.add_trace(go.Scatter(
                x=x_plot, y=active_res['y_fit'], mode='lines', name='Total Fit',
                line=dict(color='red', width=2)
            ))

            # 3. Individual Peaks
            # Peak 1
            fig.add_trace(go.Scatter(
                x=x_plot, y=active_res['y_p1'], mode='lines', name=f"P1 ({active_res['Center_1']:.1f})",
                line=dict(color='green', dash='dot', width=1.5), fill='tozeroy', fillcolor='rgba(0,128,0,0.1)'
            ))
            # Peak 2
            fig.add_trace(go.Scatter(
                x=x_plot, y=active_res['y_p2'], mode='lines', name=f"P2 ({active_res['Center_2']:.1f})",
                line=dict(color='cyan', dash='dot', width=1.5), fill='tozeroy', fillcolor='rgba(0,255,255,0.1)'
            ))
            # Peak 3 (Only if 3-Peak model)
            if active_res['Model'] == "3-Peak":
                fig.add_trace(go.Scatter(
                    x=x_plot, y=active_res['y_p3'], mode='lines', name=f"P3 ({active_res['Center_3']:.1f})",
                    line=dict(color='orange', dash='dot', width=1.5), fill='tozeroy', fillcolor='rgba(255,165,0,0.1)'
                ))

            fig.update_layout(xaxis_title="Wavenumber (cm<sup>-1</sup>)", yaxis_title="Intensity (a.u.)",
                              legend=dict(x=0.02, y=0.98))
            fig = make_publication_ready(fig)
            st.plotly_chart(fig, use_container_width=True, config=config_svg)

            # --- Comparative Hint ---
            # Compare R2 with the other model
            curr_r2 = active_res['R2']
            other_model_name = "2-Peak" if active_res['Model'] == "3-Peak" else "3-Peak"
            other_res = res2 if active_res['Model'] == "3-Peak" else res3

            if other_res:
                other_r2 = other_res['R2']
                delta = curr_r2 - other_r2

                # Visual Hint Box
                if delta > 0:
                    st.info(
                        f"✅ **Optimal Choice:** The current {active_res['Model']} model fits better by $\Delta R^2 = {delta:.5f}$. (Alternative {other_model_name} $R^2$: {other_r2:.4f})")
                else:
                    st.warning(
                        f"⚠️ **Note:** The alternative {other_model_name} model actually has a higher $R^2$ ({other_r2:.4f}). You are currently forcing the lower quality fit.")
            else:
                st.info(f"ℹ️ The alternative {other_model_name} model failed to converge.")

        with col_metrics:
            st.markdown("### Parameters")
            st.metric("R² Score", f"{active_res['R2']:.4f}")
            st.markdown("---")

            st.markdown(f"**Peak 1 (~{active_res['Center_1']:.0f})**")
            st.caption(f"Pos: {active_res['Center_1']:.2f}")
            st.caption(f"Area: {active_res['Area_1']:.2f}")

            st.markdown(f"**Peak 2 (~{active_res['Center_2']:.0f})**")
            st.caption(f"Pos: {active_res['Center_2']:.2f}")
            st.caption(f"Area: {active_res['Area_2']:.2f}")

            if active_res['Model'] == "3-Peak":
                st.markdown(f"**Peak 3 (~{active_res['Center_3']:.0f})**")
                st.caption(f"Pos: {active_res['Center_3']:.2f}")
                st.caption(f"Area: {active_res['Area_3']:.2f}")

        # --- Export ---
        st.divider()
        export_dict = {k: [v] for k, v in active_res.items() if isinstance(v, (int, float, np.float64))}
        df_export = pd.DataFrame(export_dict)
        csv = df_export.to_csv(index=False).encode('utf-8')

        st.download_button(
            label=f"📥 Download {active_res['Model']} Parameters",
            data=csv,
            file_name=f"fitting_results_{active_res['Model']}.csv",
            mime="text/csv"
        )
else:
    if not uploaded_file:
        st.info("👈 Upload data to begin.The table contains two columns: the first column is the wavenumber column named “Raman shift,” and the second column is the Raman signal intensity column named “Data.”")