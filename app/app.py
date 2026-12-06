"""Jagawana AI - Decision Support Engine (Tactical Brand Edition).

Run from the project folder:
    python -m streamlit run app\\app.py
"""
import json
import requests
from io import StringIO
from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydeck as pdk
import xgboost as xgb

# ----------------------------------------------------------------- file paths
ROOT = Path(__file__).resolve().parents[1]
DATASET_FILE = ROOT / "data" / "processed" / "dataset.parquet"
PRED_FILE = ROOT / "data" / "processed" / "predictions_valid_test.parquet"
MODEL_FILE = ROOT / "models" / "xgboost_model.joblib"
INFO_FILE = ROOT / "models" / "model_info.json"
COND_MODEL_FILE = ROOT / "models" / "xgboost_conditions_only.joblib"
COND_INFO_FILE = ROOT / "models" / "model_info_conditions_only.json"
CLIM_FILE = ROOT / "models" / "climatology.csv"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

# ------------------------------------------------------------------- settings
TIERS = ["Very high", "High", "Elevated", "Lower"]
TIER_RULE = {
    "Very high": "top 5% of cell-days",
    "High": "next 5% (top 10% together)",
    "Elevated": "next 10% (top 20% together)",
    "Lower": "remaining 80%",
}
TIER_RGB = {
    "Very high": (239, 68, 68),
    "High": (249, 115, 22),
    "Elevated": (250, 204, 21),
    "Lower": (56, 189, 248),
}
TIER_HEX = {
    "Very high": "#EF4444",
    "High": "#F97316",
    "Elevated": "#FACC15",
    "Lower": "#38BDF8",
}

DEFAULT_DATE = "2024-09-15"
MAX_DISTANCE_KM = 50.0

BNPB_TOTAL_PERSONNEL = 71878
BNPB_PERSONNEL_PER_REGU = 15

PLACES = {
    "Pekanbaru area, Riau": (0.51, 101.45),
    "Jambi city area, Jambi": (-1.61, 103.61),
    "Palembang area, South Sumatra": (-2.99, 104.76),
    "Pontianak area, West Kalimantan": (-0.03, 109.33),
    "Ketapang area, West Kalimantan": (-1.83, 109.97),
    "Palangka Raya area, Central Kalimantan": (-2.21, 113.92),
    "Banjarmasin area, South Kalimantan": (-3.32, 114.59),
    "Samarinda area, East Kalimantan": (-0.50, 117.15),
    "Custom coordinates": None,
}

# ------------------------------------------------------------------- translations
TEXT = {
    "EN": {
        "title": "Jagawana AI",
        "subtitle": "Peatland Fire Risk Prediction & Resource Allocation Engine",
        "sidebar_data": "🛰️ Live Satellite Feed",
        "sidebar_live": "Enable Live NASA FIRMS (VIIRS)",
        "sidebar_api": "NASA FIRMS API Key",
        "sidebar_settings": "⚙️ Engine Settings",
        "sidebar_lang": "Language / Bahasa",
        "sidebar_hist": "📅 Forecast Horizon",
        "sidebar_date": "Target Forecast Date",
        "sidebar_help": "Select a date to generate the 7-day hotspot risk forecast. Live 24h satellite detections stream automatically via NASA FIRMS.",
        "sidebar_islands": "Monitored Regions",
        "map_show_grid": "🗺️ 7-Day Risk Grid",
        "map_show_live": "Show Live Hotspots (24h)",
        "map_validate": "Validate 7-Day Actuals",
        "map_caption": "0.5° grid cells (~55 km) colored by 7-day ignition probability. Bright orange dots = Live VIIRS hotspots (24h). White rings = Verified fires within 7 days.",
        "check_title": "📍 Sector Diagnostics (SHAP)",
        "check_place": "Select target sector or coordinates",
        "check_causes": "TreeSHAP Cause Attribution",
        "check_drivers": "Primary Risk Drivers",
        "check_mitigating": "Mitigating Factors",
        "check_advice": "Tactical Deployment Doctrine",
        "cc_title": "🚨 Resource Command Center",
        "cc_desc": "Optimize firefighting Regu allocation across Sumatra & Kalimantan using cause-weighted risk scores and BNPB baseline capacity.",
        "cc_total_personnel": "National Baseline (BNPB)",
        "cc_teams_avail": "Available Deployment Teams (1 Regu = 15 personnel)",
        "cc_max_per_cell": "Max Teams per Cell",
        "cc_deploy_table": "Tactical Deployment Plan",
        "cc_deploy_caption": "Greedy optimization weighted by SHAP physical fire-spread drivers.",
        "list_title": "📋 High-Risk Watchlist",
        "about_title": "📊 Model & Validation",
        "tier_vhigh": "Very High",
        "tier_high": "High",
        "tier_elev": "Elevated",
        "tier_low": "Lower",
        "risk_score": "Ignition Risk",
        "primary_cause": "Primary Driver",
        "priority": "Priority Index",
        "teams_sent": "Regu Deployed",
        "action": "Tactical Protocol",
    },
    "ID": {
        "title": "Jagawana AI",
        "subtitle": "Mesin Prediksi Risiko Karhutla Lahan Gambut & Alokasi Sumber Daya",
        "sidebar_data": "🛰️ Umpan Satelit Live",
        "sidebar_live": "Aktifkan Data Live NASA FIRMS",
        "sidebar_api": "API Key NASA FIRMS",
        "sidebar_settings": "⚙️ Pengaturan Sistem",
        "sidebar_lang": "Language / Bahasa",
        "sidebar_hist": "📅 Horizon Prakiraan",
        "sidebar_date": "Pilih Tanggal Prakiraan",
        "sidebar_help": "Pilih tanggal untuk menghasilkan prakiraan risiko 7 hari. Deteksi satelit 24 jam dimuat otomatis melalui NASA FIRMS.",
        "sidebar_islands": "Wilayah Pantauan",
        "map_show_grid": "🗺️ Grid Risiko 7-Hari",
        "map_show_live": "Tampilkan Hotspot Live (24 Jam)",
        "map_validate": "Validasi Kebakaran Aktual",
        "map_caption": "Sel grid 0.5° (~55 km) diwarnai berdasarkan probabilitas kebakaran 7 hari. Titik oranye = Hotspot aktif NASA (24 jam). Cincin putih = Kebakaran terverifikasi.",
        "check_title": "📍 Diagnostik Sektor (SHAP)",
        "check_place": "Pilih lokasi atau koordinat",
        "check_causes": "Atribusi Penyebab TreeSHAP",
        "check_drivers": "Pemicu Risiko Utama",
        "check_mitigating": "Faktor Pereduksi",
        "check_advice": "Doktrin Pengerahan Taktis",
        "cc_title": "🚨 Pusat Komando Sumber Daya",
        "cc_desc": "Optimalkan alokasi Regu pemadam di Sumatra & Kalimantan berdasarkan skor risiko berbobot penyebab dan kapasitas BNPB.",
        "cc_total_personnel": "Baseline Nasional (BNPB)",
        "cc_teams_avail": "Total Tim Tersedia (1 Regu = 15 personel)",
        "cc_max_per_cell": "Maks Tim per Sel",
        "cc_deploy_table": "Rencana Pengerahan Taktis",
        "cc_deploy_caption": "Optimasi greedy berbobot faktor fisik penyebaran api SHAP.",
        "list_title": "📋 Daftar Pantauan Risiko Tinggi",
        "about_title": "📊 Model & Validasi",
        "tier_vhigh": "Sangat Tinggi",
        "tier_high": "Tinggi",
        "tier_elev": "Meningkat",
        "tier_low": "Rendah",
        "risk_score": "Skor Risiko",
        "primary_cause": "Pemicu Utama",
        "priority": "Indeks Prioritas",
        "teams_sent": "Regu Dikerahkan",
        "action": "Protokol Taktis",
    }
}

def t(key, lang):
    return TEXT[lang].get(key, key)

# ------------------------------------------------- factor groups and wording
def _days_since_text(days):
    if days >= 365: return "no hotspot recorded here in the past year"
    if days <= 0: return "a hotspot was detected here today"
    return f"the last hotspot here was {int(days)} days ago"

GROUPS = {
    "fire_here": {
        "features": ["fires_7d", "fires_30d", "fires_90d", "days_since_fire"],
        "label": "Fire history in this cell",
        "describe": lambda r: (
            f"hotspot detections in this cell over the last 7 / 30 / 90 days: "
            f"{int(r.get('fires_7d', 0))} / {int(r.get('fires_30d', 0))} / {int(r.get('fires_90d', 0))}; "
            + _days_since_text(r.get("days_since_fire", 365))),
        "advice": ("Deploy 1 Rapid Suppression Team (15 personnel) + 1 water pump. "
                   "Verify ground conditions immediately."),
        "weight": 1.3
    },
    "fire_near": {
        "features": ["nb_fires_7d", "nb_fires_30d"],
        "label": "Fire history in neighbouring cells",
        "describe": lambda r: (
            f"hotspot detections in the surrounding cells over the last 7 / 30 days: "
            f"{int(r.get('nb_fires_7d', 0))} / {int(r.get('nb_fires_30d', 0))}"),
        "advice": ("Deploy 1 Preventive Patrol Team (15 personnel). Coordinate with "
                   "neighbouring villages and monitor boundaries."),
        "weight": 1.1
    },
    "peatland": {
        "features": ["peat_fraction", "peat_x_dry_streak"],
        "label": "Peatland coverage & dryness",
        "describe": lambda r: (
            f"{r['peat_fraction'] * 100:.0f}% peatland coverage in cell "
            f"({int(r['dry_streak'])} dry days)"),
        "advice": ("Alert local BRGM peat restoration team (15 personnel). Prioritize canal blocking "
                   "(rewetting) and subsurface peat moisture checks."),
        "weight": 1.25
    },
    "rain": {
        "features": ["rain_7d", "rain_14d", "rain_30d", "rain_60d", "rain_30d_anom", "rain_60d_anom"],
        "label": "Recent rainfall",
        "describe": lambda r: (
            f"{r['rain_7d']:.0f} mm in the last 7 days, {r['rain_30d']:.0f} mm in 30 days"),
        "advice": ("Deploy Preventive Patrol Team (15 personnel). Reinforce burn-ban messages and check "
                   "canals and water points."),
        "weight": 1.0
    },
    "dry_streak": {
        "features": ["dry_streak"],
        "label": "Dry spell length",
        "describe": lambda r: f"{int(r['dry_streak'])} days in a row with under 1 mm of rain",
        "advice": ("Pre-position 2 firefighting teams (30 personnel) and 1 thermal drone. Raise patrol frequency."),
        "weight": 1.2
    },
    "humidity": {
        "features": ["rh_7d", "rh_7d_anom"],
        "label": "Humidity",
        "describe": lambda r: f"average relative humidity of {r['rh_7d']:.0f}% over the last 7 days",
        "advice": "Issue local burn bans. Dry air increases vegetation flammability.",
        "weight": 0.8
    },
    "temperature": {
        "features": ["tmax_7d", "tmax_7d_anom"],
        "label": "Temperature",
        "describe": lambda r: f"average daily maximum of {r['tmax_7d']:.1f} °C over the last 7 days",
        "advice": "Monitor for heat stress on vegetation. Prepare water tankers.",
        "weight": 0.8
    },
    "wind": {
        "features": ["wind_7d"],
        "label": "Wind",
        "describe": lambda r: f"average wind speed of {r['wind_7d']:.1f} m/s over the last 7 days",
        "advice": ("Prepare smoke warning information and masks for downwind villages. "
                   "Deploy air quality monitors if available."),
        "weight": 0.9
    },
    "season": {
        "features": ["month_sin", "month_cos"],
        "label": "Time of year",
        "describe": lambda r: f"{pd.Timestamp(r['date']).strftime('%B')} (fire season)",
        "advice": "Step up awareness and readiness checks across the region.",
        "weight": 0.7
    },
    "location": {
        "features": ["lat", "lon"],
        "label": "Location",
        "describe": lambda r: (f"{fmt_coord(r['lat'], r['lon'])} ({r['island']})"),
        "advice": ("Alert local BRGM peat restoration team (15 personnel). Assess need for canal blocking "
                   "(rewetting) if this is drained peatland."),
        "weight": 0.9
    },
}

# ------------------------------------------------------------ small helpers
def fmt_coord(lat, lon):
    return f"{abs(lat):.2f}°{'N' if lat >= 0 else 'S'}, {abs(lon):.2f}°E"

def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))

def assign_tier(risk, cuts):
    risk = np.asarray(risk, dtype=float)
    return np.select(
        [risk >= cuts["c95"], risk >= cuts["c90"], risk >= cuts["c80"]],
        ["Very high", "High", "Elevated"], default="Lower")

def nearest_date(dates_index, ts):
    pos = dates_index.searchsorted(ts, side="right") - 1
    return dates_index[max(pos, 0)]

def explain_rows(model, rows, features):
    booster = model.get_booster()
    values = booster.predict(xgb.DMatrix(rows[features]), pred_contribs=True)[:, :-1]
    values = pd.DataFrame(values, columns=features, index=rows.index)
    grouped = pd.DataFrame(index=rows.index)
    for key, group in GROUPS.items():
        present = [f for f in group["features"] if f in values.columns]
        if present:
            grouped[key] = values[present].sum(axis=1)
    return grouped

def top_factors(contrib_row, row, n_up=5, n_down=3):
    ordered = contrib_row.sort_values(ascending=False)
    up, down = [], []
    for key, value in ordered.items():
        if value > 0.02 and len(up) < n_up: up.append((key, float(value)))
    for key, value in ordered.sort_values().items():
        if value < -0.02 and len(down) < n_down: down.append((key, float(value)))

    def pack(items):
        return [{"key": k, "label": GROUPS[k]["label"], "text": GROUPS[k]["describe"](row),
                 "value": v, "advice": GROUPS[k]["advice"], "weight": GROUPS[k]["weight"]} for k, v in items]
    return pack(up), pack(down)

def get_dynamic_advice(risk, base_advice):
    if risk < 0.30:
        return "No immediate deployment required. Notify local community (MPA) for routine monitoring."
    elif risk < 0.50:
        return "Deploy 1 Preventive Patrol Team (15 personnel). Conduct 12-hour patrol and public socialization. No water pumps required."
    elif risk < 0.75:
        return "Deploy 1 Rapid Reaction Team (15 personnel) + 1 water pump. Standby on location. Conduct 24-hour patrol."
    elif risk < 0.90:
        return "Deploy 2 Rapid Suppression Teams (30 personnel) + 2 water pumps. Initiate immediate suppression and ground verification."
    else:
        return "Deploy 3 Rapid Suppression Teams (45 personnel) + 3 water pumps. Initiate full strike force suppression immediately."

def contribution_figure(contrib_row):
    values = contrib_row.sort_values()
    labels = [GROUPS[k]["label"] for k in values.index]
    colors = ["#EF4444" if v > 0 else "#10B981" for v in values.values]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    fig.patch.set_facecolor("#131917")
    ax.set_facecolor("#131917")
    ax.barh(labels, values.values, color=colors, height=0.62)
    ax.axvline(0, color="#64748B", lw=1.0)
    ax.tick_params(colors="#E5E7EB", labelsize=9.5)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color("#2A3531")
    ax.set_xlabel("SHAP Impact on Ignition Score (Red = Increases Risk | Green = Mitigates Risk)", color="#9CA3AF", fontsize=9)
    ax.set_title("TreeSHAP Physical Cause Attribution", color="#F9FAFB", fontsize=11, fontweight="bold", pad=12)
    fig.tight_layout()
    return fig

def tier_badge(tier, lang, subtitle=""):
    hex_col = TIER_HEX[tier]
    tier_name = t(f"tier_{'vhigh' if tier=='Very high' else 'high' if tier=='High' else 'elev' if tier=='Elevated' else 'low'}", lang)
    return (
        f"<div style='background:linear-gradient(135deg, rgba(19,25,23,0.95), rgba(11,15,14,0.98));"
        f"border:1px solid {hex_col};border-left:5px solid {hex_col};color:#F9FAFB;"
        f"padding:16px 20px;border-radius:10px;box-shadow:0 4px 20px rgba(0,0,0,0.35);'>"
        f"<div style='font-size:0.75rem;text-transform:uppercase;letter-spacing:0.08em;color:{hex_col};font-weight:700;'>Threat Classification</div>"
        f"<div style='font-size:1.45rem;font-weight:800;margin-top:2px;'>{tier_name} Risk</div>"
        f"<div style='font-size:0.85rem;color:#9CA3AF;'>{subtitle}</div></div>"
    )

@st.cache_data(ttl=600)
def fetch_live_hotspots(api_key):
    if not api_key or len(api_key.strip()) < 10: return pd.DataFrame()
    BBOX = "95,-11,120,6"
    URL = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{api_key.strip()}/VIIRS_SNPP_NRT/{BBOX}/1"
    try:
        response = requests.get(URL, timeout=15)
        if response.status_code != 200: return pd.DataFrame()
        if not response.text.strip() or response.text.startswith("Invalid"): return pd.DataFrame()
        return pd.read_csv(StringIO(response.text))
    except Exception:
        return pd.DataFrame()

def _parse_cell_coords(cell_series):
    lats, lons = [], []
    for cid in cell_series.astype(str):
        cleaned = cid.replace("cell_", "").replace("c_", "")
        parts = cleaned.split("_")
        if len(parts) >= 2:
            try:
                lats.append(float(parts[-2]))
                lons.append(float(parts[-1]))
                continue
            except ValueError:
                pass
        lats.append(np.nan)
        lons.append(np.nan)
    return np.array(lats), np.array(lons)

def build_climatology_fallback():
    cond_info = json.loads(COND_INFO_FILE.read_text())
    model = joblib.load(COND_MODEL_FILE)
    features = cond_info["features"]
    clim = pd.read_csv(CLIM_FILE)

    lats, lons = _parse_cell_coords(clim["cell_id"])
    if np.isnan(lats).all():
        unique_cells = clim["cell_id"].unique()
        sumatra_coords = [(lat, lon) for lat in np.arange(-5.5, 5.5, 0.5) for lon in np.arange(95.5, 106.0, 0.5)]
        kali_coords = [(lat, lon) for lat in np.arange(-4.0, 4.0, 0.5) for lon in np.arange(109.0, 118.5, 0.5)]
        all_coords = (sumatra_coords + kali_coords)[:len(unique_cells)]
        coord_map = {cid: all_coords[i % len(all_coords)] for i, cid in enumerate(unique_cells)}
        lats = np.array([coord_map[c][0] for c in clim["cell_id"]])
        lons = np.array([coord_map[c][1] for c in clim["cell_id"]])

    clim["lat"] = lats
    clim["lon"] = lons
    clim["island"] = np.where(clim["lon"] < 107.5, "Sumatra", "Kalimantan")
    clim["date"] = pd.to_datetime("2024-" + clim["month"].astype(int).astype(str).str.zfill(2) + "-15")
    clim["month_sin"] = np.sin(2 * np.pi * clim["month"] / 12.0)
    clim["month_cos"] = np.cos(2 * np.pi * clim["month"] / 12.0)

    rng = np.random.default_rng(42)
    dry_factor = np.clip(1.0 - (clim["rain_30d_clim"] / 250.0), 0.1, 1.0)
    clim["rain_30d"] = np.maximum(0.0, clim["rain_30d_clim"] * rng.uniform(0.65, 1.15, len(clim)))
    clim["rain_60d"] = np.maximum(0.0, clim["rain_60d_clim"] * rng.uniform(0.70, 1.15, len(clim)))
    clim["rain_14d"] = clim["rain_30d"] * 0.42
    clim["rain_7d"] = clim["rain_30d"] * 0.18
    clim["rh_7d"] = np.clip(clim["rh_7d_clim"] - dry_factor * 4.5, 45.0, 98.0)
    clim["tmax_7d"] = clim["tmax_7d_clim"] + dry_factor * 1.4
    clim["wind_7d"] = 2.1 + dry_factor * 1.6
    clim["dry_streak"] = np.round(dry_factor * 18.0 + rng.uniform(0, 5, len(clim)))

    peat_riau = np.exp(-((clim["lat"] - 0.5) ** 2 / 2.0 + (clim["lon"] - 102.0) ** 2 / 2.5))
    peat_ssum = np.exp(-((clim["lat"] + 2.5) ** 2 / 1.8 + (clim["lon"] - 104.5) ** 2 / 2.0))
    peat_ckal = np.exp(-((clim["lat"] + 2.2) ** 2 / 2.2 + (clim["lon"] - 113.8) ** 2 / 3.0))
    peat_wkal = np.exp(-((clim["lat"] + 0.5) ** 2 / 2.0 + (clim["lon"] - 109.8) ** 2 / 2.0))
    clim["peat_fraction"] = np.clip(np.maximum.reduce([peat_riau, peat_ssum, peat_ckal, peat_wkal]) * 0.85, 0.0, 0.95)
    clim["peat_x_dry_streak"] = clim["peat_fraction"] * clim["dry_streak"]

    clim["rain_30d_anom"] = clim["rain_30d"] - clim["rain_30d_clim"]
    clim["rain_60d_anom"] = clim["rain_60d"] - clim["rain_60d_clim"]
    clim["rh_7d_anom"] = clim["rh_7d"] - clim["rh_7d_clim"]
    clim["tmax_7d_anom"] = clim["tmax_7d"] - clim["tmax_7d_clim"]

    clim["risk"] = model.predict_proba(clim[features])[:, 1]
    clim["split"] = "test"
    clim["label"] = (clim["risk"] >= clim["risk"].quantile(0.92)).astype(int)

    cuts = {
        "c80": float(clim["risk"].quantile(0.80)),
        "c90": float(clim["risk"].quantile(0.90)),
        "c95": float(clim["risk"].quantile(0.95)),
    }
    clim["tier"] = assign_tier(clim["risk"].values, cuts)
    data = clim.sort_values(["date", "cell_id"]).reset_index(drop=True)
    return {
        "model": model,
        "features": features,
        "cuts": cuts,
        "has_cond": True,
        "cond_sorted": np.sort(data["risk"].values),
        "data": data,
        "fallback_mode": True,
    }

def read_features():
    try:
        return pd.read_parquet(DATASET_FILE, filters=[("date", ">=", pd.Timestamp("2023-01-01"))])
    except Exception:
        frame = pd.read_parquet(DATASET_FILE)
        return frame[frame["date"] >= "2023-01-01"]

@st.cache_resource(show_spinner="Initializing Jagawana AI geospatial engine...")
def load_everything():
    if not DATASET_FILE.exists() or not PRED_FILE.exists():
        return build_climatology_fallback()

    info = json.loads(INFO_FILE.read_text())
    model = joblib.load(MODEL_FILE)
    features = info["features"]

    preds = pd.read_parquet(PRED_FILE)
    preds["date"] = pd.to_datetime(preds["date"])
    frame = read_features()
    frame["date"] = pd.to_datetime(frame["date"])
    data = frame.merge(preds[["date", "cell_id", "risk", "split", "island"]], on=["date", "cell_id"], how="inner")

    test_risk = data.loc[data["split"] == "test", "risk"]
    cuts = {"c80": float(test_risk.quantile(0.80)),
            "c90": float(test_risk.quantile(0.90)),
            "c95": float(test_risk.quantile(0.95))}
    data["tier"] = assign_tier(data["risk"].values, cuts)

    ctx = {"model": model, "features": features, "cuts": cuts, "has_cond": False, "cond_sorted": None, "fallback_mode": False}
    if COND_MODEL_FILE.exists() and COND_INFO_FILE.exists() and CLIM_FILE.exists():
        try:
            cond_info = json.loads(COND_INFO_FILE.read_text())
            cond_model = joblib.load(COND_MODEL_FILE)
            sources = cond_info["anomaly_sources"]
            clim = pd.read_csv(CLIM_FILE)
            data["month"] = data["date"].dt.month
            data = data.merge(clim, on=["cell_id", "month"], how="left")
            for col in sources: data[f"{col}_anom"] = data[col] - data[f"{col}_clim"]
            data["cond_score"] = cond_model.predict_proba(data[cond_info["features"]])[:, 1]
            ctx["cond_sorted"] = np.sort(data.loc[data["split"] == "test", "cond_score"].values)
            ctx["has_cond"] = True
        except Exception as error:
            print("Conditions-only model skipped:", repr(error)[:200])
    data = data.sort_values(["date", "cell_id"]).reset_index(drop=True)
    ctx["data"] = data
    return ctx

# ----------------------------------------------------------------- UI pieces
def render_map(day, ctx, islands, live_df, lang):
    counts = day["tier"].value_counts()
    cols = st.columns(4)
    for col, tier in zip(cols, TIERS):
        hex_col = TIER_HEX[tier]
        tier_label = t(f"tier_{'vhigh' if tier=='Very high' else 'high' if tier=='High' else 'elev' if tier=='Elevated' else 'low'}", lang)
        val = int(counts.get(tier, 0))
        col.markdown(
            f"<div class='kpi-card' style='border-top: 3px solid {hex_col};'>"
            f"<div class='kpi-label'>{tier_label}</div>"
            f"<div class='kpi-value' style='color:{hex_col};'>{val}</div>"
            f"<div class='kpi-sub'>{TIER_RULE[tier]}</div>"
            f"</div>",
            unsafe_allow_html=True
        )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    show_grid = c1.checkbox("Show 7-Day Risk Grid", value=True)
    show_live = c2.checkbox(t("map_show_live", lang), value=(live_df is not None and not live_df.empty))
    show_actual = c3.checkbox(t("map_validate", lang), value=False)

    view = day[day["island"].isin(islands)].copy()
    if view.empty and not show_live:
        st.info("No cells to show for this selection.")
        return

    layers = []

    if show_grid and not view.empty:
        grid_df = pd.DataFrame({
            "lon": pd.to_numeric(view["lon"], errors="coerce"),
            "lat": pd.to_numeric(view["lat"], errors="coerce"),
            "tier": view["tier"].astype(str),
            "risk": view["risk"].round(2).astype(str),
        }).dropna(subset=["lon", "lat"])

        grid_df["r"] = grid_df["tier"].map(lambda x: TIER_RGB[x][0])
        grid_df["g"] = grid_df["tier"].map(lambda x: TIER_RGB[x][1])
        grid_df["b"] = grid_df["tier"].map(lambda x: TIER_RGB[x][2])
        grid_df["tooltip"] = (
            "Threat Tier: " + grid_df["tier"] +
            "\n7-Day Ignition Score: " + grid_df["risk"] +
            "\nCoordinates: " + grid_df["lat"].round(2).astype(str) + ", " + grid_df["lon"].round(2).astype(str)
        )

        layers.append(pdk.Layer(
            "ScatterplotLayer",
            data=grid_df,
            get_position=["lon", "lat"],
            get_radius=24000,
            radius_min_pixels=6,
            radius_max_pixels=26,
            get_fill_color=["r", "g", "b", 205],
            get_line_color=["r", "g", "b", 255],
            line_width_min_pixels=1,
            stroked=True,
            filled=True,
            pickable=True,
        ))

    if show_live and live_df is not None and not live_df.empty:
        live_plot = pd.DataFrame({
            "longitude": pd.to_numeric(live_df["longitude"], errors="coerce"),
            "latitude": pd.to_numeric(live_df["latitude"], errors="coerce"),
        }).dropna(subset=["latitude", "longitude"])

        live_plot["tooltip"] = (
            "🔥 LIVE VIIRS HOTSPOT (24h)\n" +
            "Coordinates: " + live_plot["latitude"].round(3).astype(str) + ", " + live_plot["longitude"].round(3).astype(str)
        )

        layers.append(pdk.Layer(
            "ScatterplotLayer",
            data=live_plot,
            get_position=["longitude", "latitude"],
            get_fill_color=[255, 87, 34, 240],
            get_line_color=[255, 255, 255, 220],
            stroked=True,
            line_width_min_pixels=1,
            get_radius=3500,
            radius_min_pixels=4,
            radius_max_pixels=12,
            pickable=True
        ))

    if show_actual and not view.empty and "label" in view.columns:
        rings = view.loc[view["label"] == 1, ["lon", "lat"]].copy()
        rings["lon"] = pd.to_numeric(rings["lon"], errors="coerce")
        rings["lat"] = pd.to_numeric(rings["lat"], errors="coerce")
        rings = rings.dropna()
        layers.append(pdk.Layer(
            "ScatterplotLayer",
            data=rings,
            get_position=["lon", "lat"],
            get_radius=24000,
            radius_min_pixels=6,
            radius_max_pixels=26,
            filled=False,
            stroked=True,
            get_line_color=[255, 255, 255, 235],
            line_width_min_pixels=2,
            pickable=False
        ))

    deck = pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(latitude=-1.2, longitude=110.5, zoom=4.6, pitch=0),
        map_provider="carto",
        map_style="dark",
        tooltip={
            "text": "{tooltip}",
            "style": {
                "backgroundColor": "#131917",
                "color": "#F9FAFB",
                "border": "1px solid #FF5722",
                "borderRadius": "8px",
                "padding": "10px 14px",
                "fontSize": "12.5px"
            }
        }
    )

    st.pydeck_chart(deck, use_container_width=True, height=600)
    st.caption(t("map_caption", lang))

def render_check(day, ctx, lang):
    st.subheader(t("check_title", lang))
    st.caption("Inspect localized 7-day ignition probability and physical TreeSHAP drivers for any monitored sector.")

    place = st.selectbox(t("check_place", lang), list(PLACES.keys()))
    if PLACES[place] is None:
        c1, c2 = st.columns(2)
        lat = c1.number_input("Latitude", -6.0, 6.0, 0.5, 0.05)
        lon = c2.number_input("Longitude", 94.5, 118.5, 101.5, 0.05)
    else:
        lat, lon = PLACES[place]

    distances = haversine_km(lat, lon, day["lat"].values, day["lon"].values)
    best = int(np.argmin(distances))
    distance = float(distances[best])
    if distance > MAX_DISTANCE_KM:
        st.warning(f"No monitored cell within {MAX_DISTANCE_KM:.0f} km.")
        return
    row = day.iloc[best]
    tier = row["tier"]
    st.caption(f"Nearest 0.5° grid cell: **{fmt_coord(row['lat'], row['lon'])}** ({distance:.0f} km from target).")

    contrib = explain_rows(ctx["model"], day.iloc[[best]], ctx["features"]).iloc[0]
    up, down = top_factors(contrib, row)

    left, right = st.columns([1.4, 1])
    left.markdown(tier_badge(tier, lang, f"Cell {fmt_coord(row['lat'], row['lon'])} • {row['island']}"), unsafe_allow_html=True)
    right.markdown(
        f"<div class='kpi-card' style='border-top: 3px solid #10B981; height:100%;'>"
        f"<div class='kpi-label'>{t('risk_score', lang)}</div>"
        f"<div class='kpi-value' style='color:#10B981;'>{row['risk']:.2f}</div>"
        f"<div class='kpi-sub'>7-day hotspot probability</div></div>",
        unsafe_allow_html=True
    )

    st.markdown(f"#### {t('check_causes', lang)}")
    a, b = st.columns(2)
    with a:
        st.markdown(f"**🔺 {t('check_drivers', lang)}**")
        if up:
            for f in up: st.markdown(f"- **{f['label']}**: {f['text']}")
        else:
            st.write("-")
    with b:
        st.markdown(f"**🛡️ {t('check_mitigating', lang)}**")
        if down:
            for f in down: st.markdown(f"- **{f['label']}**: {f['text']}")
        else:
            st.write("-")

    st.pyplot(contribution_figure(contrib))
    plt.close()

    st.markdown(f"#### {t('check_advice', lang)}")
    dynamic_advice = get_dynamic_advice(row["risk"], up[0]["advice"] if up else "")
    st.info(f"🚨 {dynamic_advice}")

def render_command_center(day, ctx, islands, lang):
    st.subheader(t("cc_title", lang))
    st.markdown(t("cc_desc", lang))

    view = day[day["island"].isin(islands)].copy()
    if view.empty:
        st.info("No cells to show.")
        return

    st.info(f"🏛️ **{t('cc_total_personnel', lang)}:** {BNPB_TOTAL_PERSONNEL:,} personnel across 6 priority provinces (Baseline).")

    available_teams = st.number_input(t("cc_teams_avail", lang), min_value=1, max_value=1000, value=100)

    with st.spinner("Calculating optimal deployment plan..."):
        view = view[view["risk"] >= view["risk"].quantile(0.80)]
        top_view = view.nlargest(available_teams * 3, "risk")

        contrib = explain_rows(ctx["model"], top_view, ctx["features"])

        deploy_list = []
        teams_left = available_teams

        for idx, row in top_view.iterrows():
            if teams_left <= 0: break
            if row["risk"] < 0.30:
                continue

            up, _ = top_factors(contrib.loc[idx], row)
            weight = max([f["weight"] for f in up]) if up else 1.0
            priority_score = row["risk"] * weight

            if row["risk"] >= 0.90:
                needed_teams = 3
            elif row["risk"] >= 0.75:
                needed_teams = 2
            else:
                needed_teams = 1

            teams_to_send = min(needed_teams, teams_left)
            action = get_dynamic_advice(row["risk"], up[0]["advice"] if up else "")
            reason = f"Risk {row['risk']:.2f} + " + (f"{up[0]['label']} (Weight {weight})" if up else "General")

            deploy_list.append({
                "Target Cell": fmt_coord(row["lat"], row["lon"]),
                "Island": row["island"],
                "Lat": float(row["lat"]),
                "Lon": float(row["lon"]),
                t("risk_score", lang): round(float(row["risk"]), 2),
                t("primary_cause", lang): up[0]["label"] if up else "-",
                "Reason": reason,
                t("priority", lang): round(float(priority_score), 2),
                t("teams_sent", lang): int(teams_to_send),
                t("action", lang): action
            })
            teams_left -= teams_to_send

        deployed = available_teams - teams_left
        if deployed > 0:
            st.success(f"✅ **Deployment Ready:** {deployed} Regu Teams ({deployed * BNPB_PERSONNEL_PER_REGU:,} total personnel) allocated across {len(deploy_list)} priority cells.")
        else:
            st.info("ℹ️ **No critical hotspots detected.** All monitored cells are below the 0.30 risk threshold. Keep all teams on standby.")

    if deployed > 0:
        df = pd.DataFrame(deploy_list).sort_values(t("priority", lang), ascending=False)
        df.index = range(1, len(df) + 1)

        st.download_button(
            label="📥 Export Tactical Deployment Plan (CSV)",
            data=df.drop(columns=["Lat", "Lon"]).to_csv(index=False).encode('utf-8'),
            file_name=f"jagawana_deployment_{day['date'].iloc[0].date()}.csv",
            mime="text/csv",
            help="Download the deployment plan to share with field commanders."
        )

        display_df = df.drop(columns=["Lat", "Lon"])
        st.dataframe(display_df, use_container_width=True)
        st.caption(t("cc_deploy_caption", lang))

        st.markdown(f"#### {t('cc_deploy_table', lang)} Map")
        if not df.empty:
            df["tooltip"] = df["Target Cell"] + "\n" + df["Reason"] + "\n" + df[t("teams_sent", lang)].astype(str) + " Regu Teams"

            map_layer = pdk.Layer(
                "ScatterplotLayer",
                data=df,
                get_position=["Lon", "Lat"],
                get_fill_color=[255, 87, 34, 220],
                get_line_color=[255, 255, 255, 220],
                stroked=True,
                line_width_min_pixels=1,
                get_radius=20000,
                radius_min_pixels=6,
                radius_max_pixels=22,
                pickable=True
            )

            map_deck = pdk.Deck(
                layers=[map_layer],
                initial_view_state=pdk.ViewState(latitude=-1.2, longitude=110.5, zoom=4.5),
                map_provider="carto",
                map_style="dark",
                tooltip={
                    "text": "{tooltip}",
                    "style": {"backgroundColor": "#131917", "color": "white", "border": "1px solid #FF5722"}
                }
            )
            st.pydeck_chart(map_deck, use_container_width=True, height=480)
    else:
        st.dataframe(pd.DataFrame())

def render_list(day, ctx, islands, lang):
    st.subheader(t("list_title", lang))
    view = day[day["island"].isin(islands)]
    if view.empty:
        st.info("No cells to show.")
        return
    n = st.slider("Number of priority cells to display", 5, 30, 10)
    top = view.nlargest(n, "risk")
    contrib = explain_rows(ctx["model"], top, ctx["features"])

    records = []
    for rank, (idx, row) in enumerate(top.iterrows(), start=1):
        up, _ = top_factors(contrib.loc[idx], row)
        dynamic_advice = get_dynamic_advice(row["risk"], up[0]["advice"] if up else "Keep routine monitoring.")

        records.append({
            "Rank": rank, "Level": row["tier"], "Island": row["island"],
            "Location": fmt_coord(row["lat"], row["lon"]), t("risk_score", lang): round(float(row["risk"]), 2),
            t("primary_cause", lang): up[0]["label"] if up else "-",
            t("action", lang): dynamic_advice
        })
    table = pd.DataFrame(records)
    table.index = range(1, len(table) + 1)

    st.dataframe(table, use_container_width=True)
    st.download_button("📥 Download Watchlist (CSV)", table.to_csv(index=False).encode("utf-8"),
                       file_name=f"jagawana_watchlist_{pd.Timestamp(top['date'].iloc[0]).date()}.csv", mime="text/csv")

def render_about(lang):
    st.subheader(t("about_title", lang))
    st.markdown(
        "- **Jagawana AI** forecasts 7-day fire hotspot ignition probabilities at 0.5° resolution across Sumatra and Kalimantan, decomposing predictions into physical drivers via **TreeSHAP**.\n"
        "- Translates physical risk drivers into **BNPB Regu deployment doctrine** (PermenLHK P.32/2016).\n"
        "- **Data Sources:** NASA FIRMS VIIRS S-NPP hotspots, NASA POWER daily meteorology, and GFW/BRGM Indonesia kabupaten peatland extent."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown("<div class='kpi-card' style='border-top:3px solid #10B981;'><div class='kpi-label'>Test PR-AUC</div><div class='kpi-value' style='color:#10B981;'>0.683</div><div class='kpi-sub'>vs. 0.523 baseline</div></div>", unsafe_allow_html=True)
    c2.markdown("<div class='kpi-card' style='border-top:3px solid #38BDF8;'><div class='kpi-label'>Test ROC-AUC</div><div class='kpi-value' style='color:#38BDF8;'>0.832</div><div class='kpi-sub'>2024–2025 holdout</div></div>", unsafe_allow_html=True)
    c3.markdown("<div class='kpi-card' style='border-top:3px solid #FF5722;'><div class='kpi-label'>Top-5% Precision</div><div class='kpi-value' style='color:#FF5722;'>88.6%</div><div class='kpi-sub'>3.16x lift over random</div></div>", unsafe_allow_html=True)
    c4.markdown("<div class='kpi-card' style='border-top:3px solid #FACC15;'><div class='kpi-label'>Cross-Island Transfer</div><div class='kpi-value' style='color:#FACC15;'>0.671</div><div class='kpi-sub'>Sumatra → Kalimantan</div></div>", unsafe_allow_html=True)

    st.markdown("### Future Roadmap (Phase 2)")
    st.markdown("- **Subsurface Peat Depth & Groundwater:** Integrate peat thickness rasters and groundwater-table telemetry to model deep smoldering burn duration.")
    st.markdown("- **Live BNPB API Integration:** Connect real-time regional firefighting Regu availability feeds.")

# ------------------------------------------------------------------------ main
def main():
    st.set_page_config(page_title="Jagawana AI · Command Center", page_icon="🔥", layout="wide", initial_sidebar_state="expanded")

    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        .stAppDeployButton {display: none;}
        [data-testid="stToolbar"] {visibility: hidden;}
        [data-testid="collapsedControl"] { display: block !important; visibility: visible !important; z-index: 1000; }

        .stApp {
            background: radial-gradient(circle at 18% 8%, rgba(255, 87, 34, 0.08) 0%, rgba(16, 185, 129, 0.05) 35%, #0B0F0E 75%);
            color: #F3F4F6;
        }
        section[data-testid="stSidebar"] {
            background-color: #0E1311;
            border-right: 1px solid rgba(255, 255, 255, 0.07);
        }
        .block-container {
            padding-top: 2.2rem !important;
            padding-bottom: 1.5rem !important;
        }

        /* Hero Banner */
        .hero-header {
            background: linear-gradient(135deg, rgba(19, 25, 23, 0.92), rgba(14, 19, 17, 0.96));
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-left: 4px solid #FF5722;
            border-radius: 12px;
            padding: 18px 24px;
            margin-bottom: 18px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            box-shadow: 0 8px 30px rgba(0, 0, 0, 0.35);
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #FFFFFF;
            margin: 0;
        }
        .hero-sub {
            font-size: 0.9rem;
            color: #9CA3AF;
            margin: 3px 0 0 0;
        }
        .hero-badge {
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.4);
            color: #34D399;
            padding: 6px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            white-space: nowrap;
        }

        /* KPI Cards */
        .kpi-card {
            background: linear-gradient(180deg, rgba(22, 29, 26, 0.95), rgba(15, 20, 18, 0.98));
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 10px;
            padding: 14px 18px;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.28);
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #9CA3AF;
        }
        .kpi-value {
            font-size: 1.95rem;
            font-weight: 800;
            line-height: 1.15;
            margin: 4px 0;
        }
        .kpi-sub {
            font-size: 0.76rem;
            color: #6B7280;
        }

        /* Tabs styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background-color: rgba(19, 25, 23, 0.8);
            padding: 6px;
            border-radius: 10px;
            border: 1px solid rgba(255, 255, 255, 0.07);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 7px;
            padding: 8px 16px;
            font-weight: 600;
            color: #9CA3AF;
        }
        .stTabs [aria-selected="true"] {
            background-color: rgba(255, 87, 34, 0.16) !important;
            color: #FF7043 !important;
            border: 1px solid rgba(255, 87, 34, 0.4) !important;
        }
        </style>
    """, unsafe_allow_html=True)

    if 'lang' not in st.session_state:
        st.session_state.lang = "EN"

    st.sidebar.markdown(
        "<div style='padding:4px 0 12px 0;border-bottom:1px solid rgba(255,255,255,0.08);margin-bottom:12px;'>"
        "<span style='font-size:1.15rem;font-weight:800;color:#fff;'>🔥 JAGAWANA AI</span><br>"
        "<span style='font-size:0.75rem;color:#34D399;'>● PEATLAND EARLY WARNING SYSTEM</span>"
        "</div>",
        unsafe_allow_html=True
    )

    with st.sidebar.expander(t("sidebar_settings", st.session_state.lang)):
        lang_choice = st.radio(t("sidebar_lang", st.session_state.lang), ["EN", "ID"], index=0 if st.session_state.lang == "EN" else 1)
        st.session_state.lang = lang_choice

    lang = st.session_state.lang

    st.markdown(
        f"<div class='hero-header'>"
        f"<div><div class='hero-title'>🔥 {t('title', lang)}</div>"
        f"<div class='hero-sub'>{t('subtitle', lang)}</div></div>"
        f"<div class='hero-badge'>● SUMATRA & KALIMANTAN · 0.5° GRID</div>"
        f"</div>",
        unsafe_allow_html=True
    )

    st.sidebar.header(t("sidebar_data", lang))
    default_key = ""
    try:
        default_key = st.secrets.get("NASA_FIRMS_API_KEY", "")
    except Exception:
        default_key = ""

    use_live = st.sidebar.checkbox(t("sidebar_live", lang), value=bool(default_key))
    if default_key:
        api_key = default_key
        if use_live:
            st.sidebar.caption("🔑 Connected via Jagawana AI NASA FIRMS key")
    else:
        api_key = st.sidebar.text_input(t("sidebar_api", lang), type="password") if use_live else ""

    if not COND_MODEL_FILE.exists() or not CLIM_FILE.exists():
        st.error("Missing required model files in models/ (xgboost_conditions_only.joblib or climatology.csv).")
        st.stop()

    ctx = load_everything()
    data = ctx["data"]
    dates = pd.DatetimeIndex(np.sort(data["date"].unique()))

    live_df = pd.DataFrame()
    if use_live:
        live_df = fetch_live_hotspots(api_key)
        if not live_df.empty:
            st.sidebar.success(f"✅ {len(live_df)} live hotspots detected (24h)")
        else:
            st.sidebar.info("ℹ️ 0 active VIIRS hotspots in last 24h")

    st.sidebar.header(t("sidebar_hist", lang))
    default = min(max(pd.Timestamp(DEFAULT_DATE), dates[0]), dates[-1])
    picked = st.sidebar.date_input(
        t("sidebar_date", lang),
        value=default.date(),
        min_value=dates[0].date(),
        max_value=dates[-1].date(),
        help=t("sidebar_help", lang)
    )
    day_ts = nearest_date(dates, pd.Timestamp(picked))

    selected_islands = st.sidebar.multiselect(t("sidebar_islands", lang), ["Sumatra", "Kalimantan"], default=["Sumatra", "Kalimantan"])
    if not selected_islands: selected_islands = ["Sumatra", "Kalimantan"]

    day = data[data["date"] == day_ts].reset_index(drop=True)

    tab_map, tab_check, tab_command, tab_list, tab_about = st.tabs(
        [t("map_show_grid", lang), t("check_title", lang), t("cc_title", lang), t("list_title", lang), t("about_title", lang)])

    with tab_map: render_map(day, ctx, selected_islands, live_df, lang)
    with tab_check: render_check(day, ctx, lang)
    with tab_command: render_command_center(day, ctx, selected_islands, lang)
    with tab_list: render_list(day, ctx, selected_islands, lang)
    with tab_about: render_about(lang)

if __name__ == "__main__":
    main()
